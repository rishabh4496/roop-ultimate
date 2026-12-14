# Roop Ultimate — Refactoring & Upgrade Pipeline State

**Current Gate:** `ALL STAGES COMPLETE` (`Stage 7 = COMPLETE`, 2026-12-14) — see `docs/A_TIER_VERIFICATION_REPORT.md` & §11

**Stage 0 constraint (historic):** no application source was edited during Stage 0. §2–§3 are the Stage 0 findings as written then; §4 is what Stage 1 changed, measured and decided.

---

## 1. Stage Gate Tracker

| Stage | Scope | Status | Verification Gate |
|---|---|---|---|
| **Stage 0** | Exhaustive Codebase Forensic Audit, Reference Architecture Extraction, Data Contracts & Existing-Feature Addendum | **COMPLETE** | `docs/SWAP_FORENSIC_AUDIT.md`, `docs/A_TIER_ARCHITECTURE_SPEC.md`, `docs/PIPELINE_STATE.md` |
| **Stage 1** | Missed swaps and on/off swapping: detector cascade, pose, persistent tracking through occlusion, pose-aware identity, per-person source order, pre-pass to main-pass track custody *(scope as re-issued 2026-12-12; the Stage 0 plan's TRT-fallback and `LM68_PROBE` items were not part of it, see §4.4)* | **COMPLETE** | `app/tests/test_stage1_swap_continuity.py` (28 pass): 0 unswapped frames through a 5-frame hand occlusion and a 0->70->0 head turn, 0 identity swaps between crossing faces; each control fails with its fix off. Regression benchmark PASS. Full record §4. |
| **Stage 2** | Adaptive per-track geometry and similarity alignment, forward-backward pre-pass, flow-guided mask and crop stabilization, GOP halo, TensorRT-to-CUDA per-operation replay | **IMPLEMENTED** | `tests/test_temporal_stabilizer.py` and the production-path checks in §5 |
| **Stage 3** | Swapper contract, `.dfm` ONNX adapter, TensorRT FP32 islands + strict-FP32 replay, identity strength, far-cheek feather, optional dense piecewise warp *(scope as re-issued 2026-12-13)* | **IMPLEMENTED** | `app/tools/stage3_trt_parity_gate.py`: 20 real crops, 4 models x 3 arms, max per-crop MAE < 2.0/255 and 0 non-finite: all shipped arms PASS (worst 0.366/255); the unguarded native arm FAILS at 12.8/255, which is what the islands fix. Regression benchmark PASS. Full record §6. |
| **Stage 4** | Hybrid masking, masked color and lighting, expression detail and camera-matched compositing | **IMPLEMENTED** | Synthetic occlusion IoU, extreme tones, odd-ROI halo and RTX 4070 render. Real-world visual and RTX 3060 validation remain open. |
| **Stage 5** | Restorer flicker (CodeFormer / GPEN / GFPGAN / Restore Ultra / UltraMax), Stage 1 -> 2 -> 3 frame parity and shared trajectory record, 12 GB VRAM budget *(scope as re-issued 2026-12-13; the Stage 0 plan's Stage 5 items -- `UltraMaxCudaSlot` ordering, uniform bypass, dual restorer, LivePortrait/HiFace -- are carried over, see §8.4)* | **IMPLEMENTED** | `app/tools/stage5_gate.py`, 500 frames 1080p, RTX 4070: card VRAM peak <= 9.54 GB (GPEN 512) for every restorer, 0 unswapped of 364 visible faces, 0 spurious, 0/500 frame-stamp misaligned at every range start/middle/end; UltraMax flicker -18% (frequency split off). Regression benchmark PASS bit-identical (PSNR 100 dB). Full record §8. |
| **Stage 5B** | LivePortrait region expression restorer (eyes / brows / lips factors, eye retarget + normalise, One-Euro keypoint smoothing) and a second restorer slot with a selectable expression position *(issued 2026-12-14)* | **IMPLEMENTED** | `app/tools/stage5b_expression_gate.py` (714-frame talking / blinking / glancing clip, 709 graded faces), `tests/test_stage5b_expression_restorer.py`, `tests/test_stage5b_restorer_chain.py`. Blinks, gaze and mouth slide pass; the TFI <= 1.15 bar fails for every arm INCLUDING the plain swap (1.508), see §9.3 |
| **Stage 6** | A-tier controls in React UI 2.0 (presets + expert accordions over a typed registry, every control a live `Settings` key), the preview Diagnostic View (mask overlay, tracker & pose HUD), Scene Parameter Keyframe Markers, offline guard *(scope as re-issued 2026-12-14; the Stage 0 plan's Stage 6 items -- optical-flow motion blur, `temporal_compositing` / `temporal_quality` -- are carried over, see §10.7)* | **IMPLEMENTED** | `tsc --noEmit` + `npm run build` + `verify:offline` PASS; `app/tests/test_stage6_atier_controls.py` (20) and a live-backend round-trip of all 55 controls + 4 presets (59 OK); live `acceptance_stage6_diagnostics.py` (diagnostics leave the swap bit-identical); 81/81 v2 Playwright; regression benchmark PASS bit-identical. Full record §10. |
| **Stage 7** | Automated A-tier quality/continuity harness (`scripts/verify_a_tier_swap.py`), REALY region alignment, GOP seam validation, Sliced Automation Unlock, zero-regression repo audit & fixes, React UI 2.0 offline/parity verification | **COMPLETE** | `docs/A_TIER_VERIFICATION_REPORT.md`, `scripts/verify_a_tier_swap.py` (`s7.mp4` 600f + `angle.mp4` 381f + 3-chunk GOP seam test PASS), `test_standalone_install.py` (5/5), `react-ui-v2` `verify:offline` + 81/81 E2E, regression benchmark PASS (`9.81 fps`), 314 pytest tests PASS. Full record §11. |

---

## 2. File Modification Inventory (Stages 1–7)

> Every file below is scoped for Stages 1–7 only; none have been modified during Stage 0. Companion binding policy docs (`PRECISION_POLICY.md`, `CUDA_EXECUTION_POLICY.md`, `OPTIMIZATION_PLAN.md`, `PERFORMANCE_BASELINE.md`) must be updated in the same commit whenever any Stage alters model precision, execution providers, or baseline measurements.

| Stage | Target Files to Modify / Add | Summary of Planned Change |
|---|---|---|
| **Stage 1** | `app/roop/face_util.py`, `app/roop/yoloface.py`, `app/roop/retinaface.py`, `app/roop/face_detector.py`, `app/roop/gpu_recovery.py`, `app/roop/processors/Mask_XSeg.py`, `app/roop/processors/Mask_XSeg3.py`, `app/roop/processors/Mask_RealityUX.py`, `app/roop/ProcessMgr.py` | Honor `det_size=320` on `_rescue_downscaled`; trigger pyramid/padded/downscaled rescues when `initial_dets` is empty; tighten `LM68_PROBE` from `12` to `4`; add non-fatal per-frame TRT -> CUDA/ORT session rebuild fallback to masks/enhancers/detectors instead of silent `fallback_frame` unswapped writes. |
| **Stage 2** | `app/roop/procmgr_tracking.py`, `app/roop/temporal_tracker.py`, `app/roop/temporal_state_machine.py`, `app/roop/ProcessMgr.py`, `app/roop/selected_routing.py`, `app/roop/face_contact.py`, `app/roop/tracker.py`, `app/roop/range_seek.py`, `app/roop/procmgr_runtime.py` | Sync `TemporalFaceTracker.plan`/`update` shapes & reservations across worker lead; enforce `track_veto >= acquire + margin` & restore `all_input` track-ID sorting; preserve `_adaface_embedding` & `landmark_3d_68` in `ConfidenceAwareInterpolator` & smoothers; fix `autorotate` dense landmark re-extraction & `applied_rotation_action` checks; align Stage 3 readers with `RangeSeeker` on VFR streams; wire `faceset_manager.py` into `ProcessMgr`. |
| **Stage 3** | `app/roop/processors/FaceSwapInsightFace.py`, `app/roop/processors/frame/model_registry.py`, `app/roop/processors/frame/dfm_swapper.py` *(new)*, `app/roop/face_analyser.py`, `app/roop/face_util.py`, `app/roop/geometric_alignment.py`, `app/roop/processors/frame/face_swapper.py` | Clean-room ONNX `.dfm` model loader + `MaskBundle` mask extraction; conditional MediaPipe 468/478-pt + canonical-topology Delaunay piecewise warp fallback for `\|yaw\| >= 42°`; fix legacy `ARCFACE_DST_128` coordinates in dormant `face_swapper.py`. |
| **Stage 4** | `app/roop/mask_engine.py`, `color_engine.py`, `compositor.py`, `stage4_settings.py`, `ProcessMgr.py`, `procmgr_masking.py`, `processors/Mask_RealityUX.py`, `procmgr_merger.py`, `app/settings.py`, `app/api.py`, React Studio controls and `tests/test_compositor_realism.py` | Fuse XSeg visibility, BiSeNet exclusions and a yaw-aware landmark matte before inverse warp. Apply masked color, shading and detail, then match camera acuity and grain and composite in a bounded frame ROI. |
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

---

## 4. Stage 1 Record — Missed Swaps & On/Off Swapping (2026-12-12)

Scope as re-issued on 2026-12-12: eliminate frames where a visible target face is left unswapped (missed swaps) and runs where the swap flickers on and off. Method: build the three verification scenarios first, drive them through the **real** pre-pass (`_precompute_tracks` -> `_stitch_tracks` -> occlusion absorption -> `_assign_track_sources` -> `_build_temporal_faces`) and the **real** `ProcessMgr.swap_faces` decision, find what actually fails, fix that, then check the fixes on real footage.

### 4.1 Defects found by the scenarios, and fixed

| # | Defect (measured before the fix) | Fix | Site |
|---|---|---|---|
| S1-1 | **A hand over the face dropped the swap for the whole occlusion.** When the detector keeps the face under the hand but its embedding is wrecked (0.90-1.00 from the person), the pre-pass split those 5 frames into a track of their own. The track-assignment gate refused it a source, so **5/5 occluded frames went out unswapped** (`no track entry matched`). With `identity_confidence_threshold` 0.7 (this install) the result was the same. | **Occlusion absorption.** A fragment of at most `ROOP_TRACK_OCC_ABSORB_MAX` (15) frames lying entirely inside a hole of one established track is folded into that track. Conditions: the host resumes after the hole; geometry joins at both ends (`_TRACK_STITCH_SIZE` / `_TRACK_STITCH_DIST`); no shot cut in the hole; appearance under the stitch veto (`_TRACK_STITCH_EMB`); exactly one candidate host; and no other established track explains the fragment better. Absorbed frames are marked `_occlusion_carry`. They do **not** feed the host's identity, and the identity-lock vetoes stand down on them, as they already do for `face_contact.unreliable` faces. Audit line: `of those, carried through an occlusion`. `ROOP_TRACK_OCC_ABSORB=0` disables it. | `procmgr_tracking.py` `_absorb_occlusion_fragments` (call right after the stitch); `ProcessMgr.py` identity-lock branch (`carried`); `procmgr_runtime.py` constants |
| S1-2 | **A head turn could lose the swap under the identity-confidence gate.** The track's identity mean weighted every frame equally, so a turn into profile pulled the mean toward the profile frames. With the per-frame distances measured on `roop-keep/angle.mp4` (live detector and recogniser, 311 faces: median 0.149 at \|yaw\| 0-15, 0.189 at 15-30, 0.273 at 30-45, 0.311 at 45-60, 0.565 past 60) and idconf 0.7 (bar 0.30), a 0->70->0 turn left **14 of 30 frames unswapped**. | **Pose-weighted track identity.** Each observation enters the track's identity sum with weight 1.0 at \|yaw\| <= 30, falling linearly to 0.1 at >= 60 (`identity_weight`, yaw from `head_pose.head_pose_from_kps`). It applies in the pre-pass sums, the stitch merge and the TRUEMEAN finalisation. It is **bit-identical** to the old mean when every frame is frontal (tested). The online EMA is unchanged. `ROOP_TRACK_POSE_WEIGHT=0` disables it. | `procmgr_tracking.py` `identity_weight`, `_consume`, `_stitch_tracks`, TRUEMEAN block |
| S1-3 | **`all_input` gave sources by list position, so crossing faces swapped identities.** Source *n* went to the *n*-th face of the frame's face list, an order that follows the screen. Two people crossing paths: **16 of 30 frames had a face carrying the other person's source** (17 when one is hidden behind the other). | **Per-person slots.** Each pre-pass track gets the lowest slot not held by a live track, in order of first appearance (same-frame ties left to right). Source *n* goes to the person in slot *n* for that person's whole life. Faces with no track (live detection) keep the old list order. The zero-swap watchdog now expects only faces whose person has a source. | `ProcessMgr.py` `_cast_slots`, `all_input` branch, `_zero_swap_expected`; cache cleared at the three release sites in `procmgr_batch.py` and in `ProcessMgr.py` |
| S1-4 | **ROI re-detection returned the leftmost face in the crop** (audit M6), not the face on the box that was lost. With a bystander at the crop edge, the lost face was replaced by the bystander. | The crop's faces are matched to the last box (max IoU, then nearest centre). | `ProcessMgr.py` `_detect_face_in_roi` |

### 4.2 Requirement-by-requirement verdict

"Existed" means the code is named and a passing test covers it (tests run in this stage, see §4.3). "Not built" items are listed with the measurement or reason behind them.

**Req 1 — detector cascade and rotation-aware fallback**
- Primary detector on GPU/TensorRT, selectable SCRFD 10G/2.5G or RetinaFace: **existed** (`face_util._detect_faces_raw`, `detector_engine` setting). This install runs `retinaface_r50` by the user's choice. Tests: `test_detector_resolution_options.py`, `test_retinaface_gpu_engine.py`.
- Fallback cascade only on frames where a face drops out: **existed**. Rescue passes `face_util._rescue_upscaled` / `_rescue_downscaled` / `_rescue_padded` / `_rescue_clahe` / `_rescue_rotated` (`face_util.py` :1170-1412); ROI re-detection around the predicted box (`face_util.get_all_faces_in_roi` :901, `ProcessMgr._detect_face_in_roi` :500, M6 fixed as S1-4); Kalman coast (`tracker.FaceTracker`, `MAX_COAST_FRAMES = 15`). Tests: `test_detect_overrides.py`, `test_detection_interaction_improvements.py`, `test_tracker_coasting.py`, `test_stage8_roi_derotation.py`, new `RoiRedetect`.
- Second detector (RetinaFace / YOLO-Face) in the cascade, and a ±30/±60 rotated probe: **measured, not built.** Faceset faces rotated 0-180° in 15° steps: `retinaface_r50` detects every angle on both the full path and the ROI path. SCRFD's raw pass misses 45-75° and 120-180° on one face, but its full path (with the existing rescues) recovers every angle. Close-ups at 400-1150 px, centred and clipped by the frame edge: both detectors find every face. No miss was found for a second detector or an intermediate-angle probe to recover, so either would only add cost.
- Soft-NMS across detectors: **not built.** Only one detector runs per frame, so there are no cross-detector duplicates to merge. Within-detector NMS exists (`nms.nms_keep`, `bind_instance_nms`; `test_nms.py`). A face detected twice is reported in the pre-pass table ("THE SAME FACE, detected twice", seen on `angle.mp4` track 1).
- Audit M1 (`_detect_faces_raw` forces 640, so `_rescue_downscaled`'s 320 is a no-op): **confirmed real, left unchanged.** No miss was measured on close-ups (above).

**Req 2 — dense landmarks and 3D head pose**
- 5-point + 2D-106 + 3D-68 landmarks and yaw/pitch/roll: **existed** (InsightFace `landmark_2d_106` / `landmark_3d_68`, lazy lm68; `head_pose.head_pose_from_kps` / `solve_pose_5pt`). Tests: `test_head_pose.py`, `test_landmark_symmetry.py`. Stage 1 now uses the pose for identity weighting (S1-2).
- Confidence-weighted fusion of occluded-side landmarks by 3D pose projection past 35° yaw: **not built.** It moves the alignment and mask of every profile swap. That is a pixel change that needs the fidelity A/B in `PRECISION_POLICY.md`. And no missed swap or on/off frame in this stage traced to landmark instability. It belongs with the Stage 3 profile warp (`|yaw| >= 42°`), where the same landmarks drive the warp.

**Req 3 — persistent tracker**
- Kalman box state + IoU / composite association: **existed** (`tracker.FaceTracker`; pre-pass Hungarian over IoU/appearance in `_precompute_tracks`). Tests: `test_face_tracker.py`, `test_tracker_coasting.py`, `test_association_cost.py`, `test_track_assignment.py`.
- Identity updated only on good frames: **existed** for contact / blur (`emb_dirty` reset, `face_contact.unreliable`). **Built** for pose (S1-2: profile frames count at 0.1).
- Acquire / hold hysteresis: **existed** as distance gates. Acquire = track assignment `_TRACK_EMB_MAX` 0.7 and match threshold 0.75; hold = `ROOP_SELECTED_HOLD` 0.95 and track veto `ROOP_TRACK_VETO` 0.85 (`selected_routing.compute_selected_assignment`). Tests: `test_selected_track_hold.py`, `test_identity_lock.py`. **Not retuned to the requested 0.42-0.48 / 0.24-0.30 similarity** (distance 0.52-0.58 / 0.70-0.76). That is tighter than the current hold, and a tighter hold can only remove swaps. AGENTS.md also requires the measured distribution before moving a gate, and none of this stage's failures came from the gate values.
- Occlusion grace window: **existed** as gap-fill (`ROOP_TEMPORAL_GAP` 10) plus Kalman coast (15) plus flow bridge (`test_track_gapfill.py`, `test_flow_gapfill.py`), but only for a face the detector *lost*. **Built:** S1-1 covers a face the detector *kept* with a wrecked embedding, up to 15 frames.
- Ramp `swap_weight` 0->1 over 3 frames on entry/exit: **not built.** None existed. After S1-1..3 the scenarios have no on/off inside a track: a track is swapped whole or not at all. So a ramp would only act at track starts and ends. Those are shot cuts (where a ramp would show 2 frames of half-original face, a new flicker) and edge entries (where it cannot be seen). The off frames left on `s1.mp4` are 1-2-frame fragments at cuts (§4.3), which a ramp would make visible rather than remove.

**Req 4 — multi-angle source identity bank:** **existed.** V2 `.fsz` with nine yaw bins and a 3×3 yaw/pitch matrix (`faceset_v2.POSE_BINS`, `get_pose_matched_embedding` :1264 with top-3 slerp, `slerp_vectors` :1230), `FaceSet.get_pose_matched_embedding` :164, `FaceSet.select_pose_aware_reference` :359 used by the main pass (`ProcessMgr.py` :6403) and the pre-pass (`procmgr_tracking.py` :3871), `stage0_preflight` per-cell table. Tests: `test_faceset_v2.py`, `test_facemgr_v2_banking.py::test_get_pose_matched_embedding_gpu_slerp`, `test_stage0_preflight.py` (185 pass together).

**Req 5 — pre-pass / main-pass track custody:** **existed.** The pre-pass writes `_temporal_faces[frame]` (faces stamped `_track_id`) and `_track_source_map {track: (source, identity mean)}`. The main pass reads them, not a fresh detection, wherever the pre-pass covered the frame. Tests: `test_temporal_faces_replay.py`, `test_identity_confidence_track.py`, `test_prepass_interval_pipeline.py`. Stage 1 adds two fields to that contract: `_occlusion_carry` (S1-1), and per-person slots derived from it (S1-3).

### 4.3 Verification

**Gate tests — `app/tests/test_stage1_swap_continuity.py`, 28 pass.** Each scenario runs the real pre-pass and real `swap_faces` on scripted detections; only the detector and the compositor are stood in.

| Scenario | Result | Control (fix off) |
|---|---|---|
| (a) 5-frame hand occlusion, detection lost | 0 unswapped | — (gap-fill already covered it) |
| (a) 5-frame hand occlusion, detection kept with embedding at 0.90 / 1.00 | 0 unswapped, 5 carried | absorption off: frames 10-14 unswapped |
| (a) same, `identity_confidence_threshold` 0.7 | 0 unswapped | — |
| (b) 0->70->0 turn, measured `angle.mp4` distances | 0 unswapped | — |
| (b) same, detector loses the face past 60° | 0 unswapped | — |
| (b) same, idconf 0.7 | 0 unswapped | pose weighting off: >= 10 unswapped (14 in the probe) |
| (c) two faces crossing, `selected` and `all_input`, both visible | 0 identity swaps, 0 misses | old `all_input` order: >= 10 wrong frames (16 in the probe) |
| (c) same, one face hidden behind the other for 4 frames | 0 identity swaps, 0 misses | — |

Also covered: every absorption guard (stranger who never leaves, cut in the hole, fragment explained by another established track, off the host's path, past the appearance veto, two possible hosts, switch off); host identity not fed by absorbed frames; `identity_weight` curve; bit-identical track mean on an all-frontal clip; `_cast_slots` order, late entrant, slot reuse; the watchdog expectation; ROI re-detect returning the face on the last box.

**Existing suites around the touched code:** 36 files (tracking, stitch, re-ID, gap-fill, association, identity lock / confidence / pins, bystander veto, selected hold, pre-pass, temporal replay, NMS, ROI derotation, head pose, shot boundaries): **530 pass, 0 fail.** Identity bank / pose / preflight files: **185 pass.** Watchdog files: **72 pass** (one existing test called `_zero_swap_expected` unbound on a bare namespace; the slot lookup is optional there).

**Real footage** (live config: hyperswap, GPEN 256, RealityUX, TensorRT, `retinaface_r50`, idconf 0.7; `tests/two_face_video.py`; new vs `ROOP_TRACK_OCC_ABSORB=0 ROOP_TRACK_POSE_WEIGHT=0`):
- `single/s1.mp4` (hand sweeping a moving face, 206 frames): **201/205 swapped (98.0%), 6 on/off transitions in both arms.** The fixes change nothing here: the 12-12 track-mean fix already carries s1's occlusion frames. The off frames are 1-2-frame fragments at cuts (6, 120-121, 158) refused by the assignment gate.
- `angle.mp4` (head turn through the back of the head, 381 frames): **304/312 swapped (97.4%), 4 transitions in both arms; 0 wrong faceset.** All 8 unswapped frames (277-300) are detections on the **back of the head** (checked visually: skull and ear, no face). Leaving them alone is correct, and the absorption's appearance veto is what stops them being pulled into the person's track (track 1, 0.87 from the person). The real track means here are 0.03-0.05, so pose weighting does not change them.

**Regression benchmark** (`python run.py --benchmark --benchmark-mode regression`, 300 frames 1080p, RTX 4070): **PASS** against the HEAD baseline recorded this morning (20261212-135846). 300/300 swapped, face SSIM mean 0.9916 / min 0.9891 (unchanged), fps 9.49 -> 10.27 (run-to-run noise, not a speed claim).

**`all_input` on real two-person footage** (`double/d1`-`d6`, first 600 frames, real pre-pass, `retinaface_r50`; a decision probe, not a render). Count of tracks whose source changes during their life: old list order **d1: 1 track (175 frames: person 0 drops from source 0 to source 1 when the second person enters on their left), d4: 2 tracks (23 frames)**; per-person slots **0 on every clip**. d2, d3, d5, d6: identical (both people in shot from the first frame, so slots = left to right = the old order).

**Full suite** (`app/env/Scripts/python.exe -m pytest` from the repo root, 46 min): **8545 passed, 0 failed**, 34 skipped, 12 xfailed, 1331 subtests passed.

### 4.4 Modified files (exact)

| File | Change |
|---|---|
| `app/roop/procmgr_runtime.py` | `_TRACK_OCC_ABSORB`, `_TRACK_OCC_ABSORB_MAX`, `_TRACK_POSE_WEIGHT`, `_POSE_W_FULL_DEG` / `_POSE_W_ZERO_DEG` / `_POSE_W_FLOOR`, `AUDIT_OCC_CARRY` |
| `app/roop/procmgr_tracking.py` | `identity_weight`; weighted identity sums in `_consume`, `_stitch_tracks` and TRUEMEAN; new `_absorb_occlusion_fragments` and its call after the stitch (prints `[Track] N occlusion fragment(s) ... folded into the track they interrupt`) |
| `app/roop/ProcessMgr.py` | identity-lock branch honours `_occlusion_carry`; `_cast_slots` + `all_input` per-person branch; `_zero_swap_expected` follows the slots; `_detect_face_in_roi` picks the face on the last box; slot cache cleared on release |
| `app/roop/procmgr_batch.py` | slot cache cleared at the three release sites |
| `app/tests/test_stage1_swap_continuity.py` | new, 28 tests |
| `docs/PIPELINE_STATE.md`, `docs/CHANGELOG.md` | this record |

Not in this stage (from the Stage 0 plan's Stage 1 row): per-frame TRT -> CUDA session rebuild for masks / enhancers / detectors (audit §4), and tightening `LM68_PROBE` 12 -> 4. Neither caused a missed swap or on/off frame in the scenarios or the footage above. They remain open for the stage that takes up execution resilience.

New switches (A/B only; both default on): `ROOP_TRACK_OCC_ABSORB=0`, `ROOP_TRACK_OCC_ABSORB_MAX=<frames>`, `ROOP_TRACK_POSE_WEIGHT=0`.

## 5. Stage 2 — Temporal stabilization and execution resilience

### 5.1 Render integration

- **Geometry.** `temporal_stabilizer.TemporalStabilizer` owns causal One-Euro state per track. A shared cutoff follows five-point motion and smooths the bounding box, pose, swap weight when supplied, and available 5-, 68-, 106- and 203-point landmarks. Full-frame histogram and pixel MAD detect cuts, and a bbox jump releases a single track. LivePortrait's optional 203-point blink landmarks advance in crop space with separate histories for the swap and target crops.
- **Offline look-ahead.** `procmgr_tracking._build_temporal_faces` passes each pre-pass track to `smooth_track`. It uses symmetric forward-backward passes over contiguous shot segments and retains the filtered affine with the pre-pass face. `ProcessMgr.process_face` uses that same affine for crop sampling and paste. Scale and rotation are filtered as log scale and unwrapped angle alongside translation, with sample aspect ratio restored after reconstruction. Explicit EMA, Kalman and pre-pass filter selections retain their established paths.
- **Masks and crop texture.** `one_euro.MaskStabilizer` computes backward DIS flow on the aligned plate and reprojects the prior soft mask. Photometric residual and sampling bounds control the local carry. Each mask processor has its own per-track history. A cut, missing track or teleport drops the stale history. The existing `stabilize_hf_texture` toggle applies to the enhanced crop when present and to the swap crop otherwise. The final paste matte consumes a supplied `swap_weight`.
- **GOP overlap.** `distributed_render.plan_chunks` extends each child decode to include leading context from an IDR at least 12 frames before the chunk where the project trim allows it, plus up to 12 look-ahead frames. The reader and inference process the halo. All three in-memory writers emit the logical output window, so each chunk starts its own encoded GOP and the parent keeps the original frame and audio timeline.
- **Execution.** `trt_health` validates host and bound device outputs before model-specific postprocessing. Errors, elapsed deadlines, and invalid tensors trigger a CUDA replay of the same feeds and bindings. CUDA admission is verified and a failure on both providers is raised through the frame dispatcher. The first failure per operation is logged. The ORT watchdog requests cooperative termination. A non-returning native or driver kernel may still require a process restart.

### 5.2 Verification

- The seeded tests pass the 80% static variance gate on 5/68/106/203 points. The five-point reduction is **93.70% causal** and **96.89% offline**. Peak error on an 8 px/frame pan with concurrent rotation is **1.101 px**, with **zero bleed frames** at a cut or teleport. Tests also verify forward/backward symmetry, a shear-free affine, immediate synthetic hand release and state expiry across 50,001 frames.
- The GOP fixture stream-copies a 48-frame decode chunk with B-frames and verifies that its output window emits exactly the middle 24 source frames. The execution tests inject TensorRT exceptions, timeout, NaN, Inf and zero tensors. The RTX 4070 test verifies that a live TensorRT zero tensor triggers a CUDA replay into the original bound device buffer.
- A headless render on one RTX 4070 processed 60 and 72 frames for two logical chunks of 48 frames. Both outputs began on an IDR, and stream-copy concat produced exactly 96 frames. Stage 4 verified the emitted range and wrote each chunk into its requested workspace.
- RTX 4070 regression (20 threads, 300-frame fixture) passed with 300/300 decided and visibly changed frames and 0.9911 mean face SSIM against the existing golden.
- The isolated CPU probe used a 1080p frame, three dense landmark sets and one 256×256 mask for 600 frames per case. Median overhead was **0.45 ms** for the static guide and **2.20 ms** for a moving, textured guide (p95 1.02 and 2.99 ms). The moving case exceeds the 1.5 ms target.
- The earlier 64 px guide implementation passed both enabled arms of a 600-frame RTX 4070 ABBA run with 600/600 visibly changed frames. End-to-end fps was 14.58 / 13.38 / 14.85 / 14.51, with a 14.48 / 14.57 null. The enabled runs took 5 and 1 seconds to finalize, so the end-to-end effect was unresolved. Each arm processed 744 face instances including block warm-up. The final 96 px guide reuses one flow grid across mask stages.
- The final 96 px build also passed the 600-frame RTX 4070 regression with **600/600** decided and visibly changed frames and **0.9916** mean face SSIM. The live setup was HyperSwap, GPEN 256, RealityUX and RetinaFace R50 on TensorRT. The harness requested 20 threads and the runtime used eight stabilization workers with identical 24-frame blocks across the benchmark arms.

`ROOP_TEMPORAL_STABILIZER=0` selects the prior temporal path for A/B checks. The CUDA guard, watchdog and distributed overlap are independent. The 3060 hardware gate and two-physical-GPU seam validation remain open. Timeline automation rebasing and the Stage 5 restorer redesign remain in their own stages.

---

## 6. Stage 3 — Swapper contract, TensorRT hardening, profile geometry (2026-12-13)

Scope as re-issued 2026-12-13 (`.pinokio-sessions/20261213-203337-e880f180/request.md`): one swapper interface with
exact per-model alignment and normalisation; pose-adaptive geometry, identity strength and far-cheek feathering past
60°; TensorRT FP32 islands, an engine identity that covers the model and the runtime, a NaN/Inf/all-zero FP32
re-run; a sharpness-preserving inverse warp; an optional dense piecewise warp; a `.dfm` adapter. Evidence and logs:
`.pinokio-sessions/20261213-203337-e880f180/output/`.

### 6.1 Requirement-by-requirement verdict

**1. Unified swapper abstraction.** `roop/swapper_contract.py`: a frozen `SwapperContract` per `SWAP_MODELS` entry
(canonical template, crop size, input range, output range, identity mode). `FaceSwapInsightFace.model_contract`
carries it. The table audit (`audit_table`) finds **0 problems across 30 models**. Templates: `arcface_128` for
inswapper / reswapper / hyperswap / realswap; `arcface_112_v1` for ghost / simswap / simswap_512; `ffhq_512` for
blendswap / uniface / instyleswapper / cscs; `mtcnn_512` for hififace. Input ranges: [0,1] or [-1,1] as the graphs
were trained, and imagenet for simswap. `face_util.swap_template_points` now resolves `arcface_112`, `arcface_128`,
`ffhq_256` and `<template>@<scale>` explicitly. The dormant `processors/frame/face_swapper.py` (no production
caller) had the unshifted `ARCFACE_DST_128`; it now uses the shared template and a cubic warp.

- **Double resize:** with no enhancer, the 256 swap crop was resized 256 -> 512 bicubic and then warped into the frame.
  `ROOP_PASTE_SINGLE_RESAMPLE` (default on) now warps it once. With the live GPEN 256 at blend 0.97, this only
  touches the 3% blend layer.
- **DFM:** `processors/frame/dfm_swapper.py` (`dfm:<name>` keys from `models/dfm/*.dfm`, a `.dfm.json` sidecar for
  template / scale / morph). It inspects NHWC/NCHW, the optional `morph_value` and the face / celeb-mask outputs,
  converts RGB to BGR and layout, and returns `out_face` with `celeb_mask * face_mask` through `take_masks()`.
  Because it is a swapper key, it goes through the same tracking, Stage 2 stabilisation, mask / colour / grain and
  expression restoration as every other model. **Unverified on a real `.dfm`:** none is installed. Tests use
  synthetic DFM-shaped graphs.

**2. 3D-aware geometry.**

- *Pose-adaptive multi-region alignment of the swap INPUT:* **not built, deliberately.** A denser input template
  (ear / nose / chin) doubled features on `b1.mp4` (A-tier spec §3.3), and the 5-point similarity input stays. The
  multi-region term is applied after the swap instead, as the dense warp below. `geometric_alignment.PoseAwareAlignmentSolver`
  still has no production caller.
- *Identity strength:* `swap_identity_strength` (Settings / `ROOP_SWAP_IDENTITY_STRENGTH`, v2 Fine-tune > Pose)
  slerps the swapper's identity vector from the target's own toward the source. The target side is the pre-pass
  track mean when the face has one, so the mix does not jitter. Site: `ProcessMgr.process_face` after the Identity
  Blender. Image-source, CSCS and DFM swappers are skipped. At 1.0, the default, it is not applied (bit-identical).
  Measured on 18 real crops with hyperswap, ArcFace cosine of the output to source / target: 0.785 / 0.09 at 1.0,
  0.755 / 0.19 at 0.85, 0.617 / 0.38 at 0.7, 0.205 / 0.79 at 0.5, and 0.968 to the target at 0. Sheet:
  `output/identity_strength/`.
- *Contour morph:* toward the SOURCE jaw is the existing `jaw_reshape` / `jaw_reshape_strength` (post-composite
  liquify, `ProcessMgr` ~8160). Toward the TARGET silhouette is `swap_contour_morph` inside the dense warp.
- *Pose-matched source embeddings past 60°:* already in place since Stage 1, and not changed.
  `FaceSet.select_pose_aware_reference` / V2 `.fsz` slerp pick the source angle that matches the target's yaw.
  `app/tests/test_pose_source_selector.py`, `test_facemgr_v2_banking.py` and `tests/test_stage4_geometric_alignment.py`
  give 38 passed, including `test_prefers_matching_lateral_pose_over_frontal` and
  `test_profile_without_profile_source_requests_3d`.
- *Far-cheek feather past 60°:* `roop/profile_feather.py`, applied in `procmgr_masking.paste_upscale` after the
  hull / blur matte and before the swap's own `extend` union, so its nose and lips still paste. A uniform blur
  leaves about 50% swap alpha ON the silhouette. From 55° (full by 70°), the matte now ramps to exactly 0 at the
  far-side hull edge over 12% of the face width. **Default on** (`ROOP_FAR_CHEEK_FEATHER=0` disables it).
  - A/B on `roop-keep/angle.mp4` (381 frames, live config, 20 threads, arms off / on / on / off): the feather
    touched 110 faces and changed 198 frames (mean 0.131/255 per frame). The off-vs-off null changed 46 frames
    (0.031) and on-vs-on changed 0.
  - The changes sit on the far-side silhouette band, where they remove part of the ghost edge (sheet
    `output/feather_ab/feather_ab_edges.jpg`). Time: off 47.5 / 46.5 s, on 45.9 / 46.0 s.

**3. TensorRT hardening.** See `PRECISION_POLICY.md` "Stage 3".

- FP32 islands (`trt_graph_surgery`, classifier v3) are applied by the native builder (`swap_quantization`).
  - They now cover decomposed AdaIN variance, GridSample and the output head; Conv / MatMul stay FP16 and Casts are
    never pinned.
  - The ORT TRT EP, which is production at `swap_quantization=off`, has no per-layer API and keeps its guarded
    heuristics.
- The native builder also gained a batch-1 optimisation profile, without which hififace never built.
- Engine identity:
  - The ORT cache directory carries precision, GPU / SM, CUDA, driver, TRT and ORT.
  - Byte-loaded swap models now get a weight-hash engine prefix: hyperswap_1b had run 1a's engine, 4.89/255 off.
  - Native engines carry `cls=3`.
  - Path-loaded models remain keyed by file name.
- NaN / Inf / all-zero: Stage 2's `trt_health` replay already wraps every strict TRT session, the swapper's
  included. Stage 3 makes the replay strict FP32 (`use_tf32=0`). `app/tests/test_stage3_swapper_nan_replay.py`
  poisons the real inswapper TRT output three ways; the replayed frame equals CPU FP32 within 1e-3.

**4. Sharpness-preserving inverse warp.** **The premise did not hold: the face paste was already bicubic** on every
path.
- CPU: `procmgr_masking._paste_interp`, with `ROOP_PASTE_INTERP=lanczos4` opt-in.
- GPU: `optimized_processor` grid_sample bicubic, and `cuda_warp_affine` bicubic.
- Only mattes are bilinear, which is correct for alpha.

Measured on the 20 real crops, warped back at 0.75-2x with 0 / 7° rotation (`output/warpback/`):
- Upscale pastes (the 256 crop into 1080p): bilinear keeps 93.7-95.3% of the scene's gradient energy, cubic
  97.8-98.9%, lanczos4 97.7-98.6%, at PSNR +0.02-0.08 dB over cubic and 3x the time.
- Downscale: cubic +3-4 dB over bilinear, lanczos4 +0.0-0.9 dB over cubic.

No change: cubic stays the default.

**Addendum 1, `dense_piecewise_warp`** (`roop/dense_warp.py`; Settings / `ROOP_DENSE_PIECEWISE_WARP`; v2 Fine-tune >
Pose with the `swap_contour_morph` slider).
- **How it works:**
  - The 1k3d68 net runs on the target crop and the swap crop with the same box.
  - 68 landmarks, weighted by region (jaw, mouth, nose, eyes, brows), move onto the target's; 16 border anchors stay
    fixed.
  - Triangulation is Delaunay on the destination, with a 4 px² sliver guard and per-vertex relaxation of folded
    triangles. The resample is a cubic remap, and the swap net's mask follows the warp.
  - Gate: 40-75° or an open mouth (inner-lip gap / width >= 0.35).
- **MediaPipe 468/478 is not installed and has no bundled model.** A fixed frontal 68-point topology inverts on
  profiles, which is why the triangulation is per frame (always a valid mesh).
- **Measured** with `tools/stage3_geometry_probe.py --warp` on 484 real faces (7 clips). The warp is driven by the
  68-point net and SCORED by the 106-point net, a different network:
  - At 40-60° the landmark residual drops 5.22 -> 4.84 px; at 60-85° it drops 6.18 -> 5.65 px.
  - Identity cosine to the source drops 0.792 -> 0.707 and 0.782 -> 0.680.
  - Cost: ~12 ms CPU per warped face. It applies on 94-97% of faces.
- **Contour + mouth only** loses 0.04-0.06 identity for a 1-4% gain. At 60-85° the independent contour residual
  gets worse (7.12 -> 7.33 px), because the two landmark nets disagree on profile contours.
- **Shipped OFF**, as the optional mode the request asked for, with the measured trade stated in its help text.

### 6.2 Verification

- **Parity gate** (`tools/stage3_trt_parity_gate.py --native`, 20 real crops: 4 frontal, 4 at 45°, 4 at 70°, 4
  low-light, 4 highlight; FP32 ORT CPU reference). Pass condition: max per-crop MAE < 2.0/255 and 0 non-finite.

  | Model | Production ORT TRT | Native + islands | Native, no islands |
  |---|---|---|---|
  | inswapper_128 | 0.366, PASS | 0.324, PASS | **12.808, FAIL** (max abs 248) |
  | hyperswap_1a | 0.040, PASS | 0.040, PASS | 0.041, PASS |
  | hyperswap_1b | 0.062, PASS | 0.063, PASS | 0.059, PASS |
  | hififace_unofficial_256 | 0.110, PASS | 0.106, PASS | 0.096, PASS |

  0 non-finite in every arm. On hyperswap the islands cost +46% (6.57 vs 4.50 ms) for nothing; the native guard
  stays off for FP16-weight graphs by default (`graph_is_half`). Logs: `output/parity/` and `output/parity_rerun/`.
- **Tests:** `app/tests/test_stage3_*.py` (11 files) plus `tests/test_trt_graph_surgery.py`,
  `test_trt_build_guard.py`, `test_paste_interp.py`, `test_exception_visibility.py` and `test_settings_wiring.py`
  all pass. The live replay test runs on the RTX 4070.
- **Regression benchmark** (300 frames, 20 threads, live config): PASS. 300/300 frames decided and changed, face SSIM
  0.9902 mean / 0.9884 min against the 2026-12-12 golden, fps 9.49 -> 10.25.
- **Full suite:** see the commit.
- **Not run:** RTX 3060; a 600-frame A/B of the feather (`angle.mp4` has 381 frames); a real `.dfm`.
- **Pre-existing artifact seen in both feather arms:** around frame 218 of `angle.mp4`, a second set of eyes is
  pasted onto a forehead, apparently a false detection. It is not caused by this stage and was not chased here.

---

## 7. Stage 4 — Hybrid compositing and camera matching (2026-12-13)

### Render integration

- RealityUX defaults to the four-level Laplacian compositor. Studio exposes 3–5 pyramid levels, soft alpha with the same mask and color stages, and a legacy mode. Other mask-only chains use their existing paste path.
- XSeg visibility, BiSeNet region labels, the anatomical boundary and the Stage 3 far-cheek taper register on a 256-pixel aligned grid. Each matte layer uses a separate Stage 2 history key when mask stabilization has a track. Current XSeg holes and semantic exclusions constrain the stabilized result before inverse warp, so carried history cannot paint into a newly protected pixel. Additional mask processors, painted exclusions, explicit polygon inclusions, swap model mattes and face ownership also feed the paste. The XSeg slider ranges from −100 to +100. Positive values grow protected areas by up to 16 aligned pixels. Erode/dilate, Gaussian blur and the four border fades operate on the aligned grid.
- DFL MKL, HM-MVGD-CFG, RCT/Lab Reinhard, SOT and IDT use paired samples from the intersection of visible XSeg skin, BiSeNet skin and the final matte. The OpenCV/NumPy implementation uses regularized covariance transport and bounded RGB displacement. Lighting blends mask-normalized low-frequency luminance and a restrained highlight band. When the existing small-card memory policy disables BiSeNet, XSeg and the anatomical boundary stay active and effects requiring a semantic skin mask are skipped.
- The frame ROI uses target Laplacian energy and local gradient direction to temper swap acuity. Luminance and chroma noise are estimated from high-pass plate residuals over valid skin, with visible neck samples where available. The grain seed is deterministic per frame, track and ROI. The pyramid uses exact sizes at each level, preserves zero-alpha pixels and bounds transition values to avoid ringing.

### Addendum to Stage 4

- `dynamic_detail_strength` defaults to 0.35. Bilateral frequency separation isolates a bounded target wrinkle band around the nasolabial, brow and eye regions. It modulates luminance on visible skin while retaining the generated face's geometry and static detail.
- Independent RGB, exposure and saturation controls grade BiSeNet skin, eyebrows, lips and hair where the final matte admits the change. Region preservation wins over grading.

### Verification

- `tests/test_compositor_realism.py` checks over 95% hand/glasses overlap through the production paste at four scales, exact plate preservation inside opaque occluders, extreme 10/245 colors without non-finite values or clipping, and halo-free blending at 3–5 levels on odd ROIs. It also checks yaw taper, mask controls, lighting, wrinkle shading, per-region grading and deterministic chroma grain. Synthetic overlays supply ground-truth model masks, so they measure preservation through the compositor.
- The first RTX 4070 run visibly swapped 300/300 frames. Against the Stage 3 golden it missed the face SSIM and PSNR thresholds at 0.9688 and 33.3261 dB. Stage 4 settings now form part of the regression look signature, and the legacy signature is available through legacy compositing. The dedicated 600-frame RTX 4070 repeat passed against its Stage 4 baseline with 600/600 visibly changed frames and mean and minimum face SSIM of 1.000. The mask, color, camera and pyramid stages each recorded 894 calls including overlap warm-up. Reports are in `.roop/regression/runs/20261213-224030/` and `.roop/regression/runs/20261213-224553/`.
- On the 206-frame real hand-sweep clip (`single/s1.mp4`), both modes decided 200/206 swaps. Stage 4 crossed the benchmark's 4/255 whole-face mean-change threshold on 183/204 evaluable frames and legacy on 193/204. Side-by-side inspection of frames that crossed the threshold only in legacy showed swapped features still visible behind the hand in Stage 4. Reports are in `.roop/regression/runs/20261213-224802/` and `.roop/regression/runs/20261213-224935/`.
- Broader validation across real occluders and lighting, perceptual indistinguishability from native footage and the physical RTX 3060 profile remain open. XSeg3, Clip2Seg and SAM refinements from the original roadmap remain in their existing engines.

---

## 8. Stage 5 — Restorer flicker, 3-stage parity, 12 GB budget (2026-12-14)

*Scope as re-issued 2026-12-13: restorer flicker (CodeFormer / GPEN / GFPGAN / Restore Ultra / UltraMax), the Stage 1 -> 2 -> 3 hand-off, and the 12 GB VRAM budget. The Stage 0 plan's Stage 5 items (`UltraMaxCudaSlot` nan ordering, uniform restorer bypass, dual-restorer clarity path, LivePortrait / HiFace wrinkles) were not part of it and are carried over, not done.*

### 8.1 The gate: `app/tools/stage5_gate.py`

- **Clip** (`.pinokio-sessions/stage5/stage5_gate_clip.mp4`, built once): 500 frames 1080p. Frames 0-59, 210-249 and 450-499 are `testsrc2` (no face). 60-209 is `s5` scaled from 4K, and 250-449 is `d1`. Ground-truth active ranges: 60-209 and 250-449.
- **Frame index:** every frame carries a 16-bit barcode (bottom-left, 24 px blocks), stamped on the source and read back from the output. This makes index alignment a fact rather than a PSNR guess. A static background had tied the PSNR matcher at -1 in v0.
- **Measures:**
  - **Card peak VRAM:** NVML, 50 ms; on WDDM the per-process figure is 0.
  - **fps:** 500 / wall time.
  - **Unswapped faces:** source detector boxes (score >= 0.5, >= 48 px) whose output differs from the source by <= 4/255.
  - **Spurious swaps:** swap-log frames outside the active ranges.
  - **Stamp misalignment** and the swapped count per range, plus the decoded stamps ±2 frames at the start, middle and end of each range.
  - **Flicker:** the motion-compensated high band (σ 1.5) temporal change inside the face boxes, output minus source (`flicker_excess`). Flow (DIS medium) is computed on the SOURCE, so it is the same for every arm.
- **Detail** (`app/tools/stage5_detail.py`): the mean |high band| in the same boxes. This catches a "flicker fix" that only blurs.
- **Determinism:** two null runs of the same config gave identical flicker (0.1039 / 0.1039), so differences below 0.001 are real but small.

### 8.2 Results (RTX 4070 12 GB, live config, `--threads 20`)

All arms: **0 unswapped of 364 visible faces, 0 spurious, 0 stamp-misaligned of 500, 150/150 + 200/200 swapped in range**. At every range edge, each frame decoded its own stamp (58..62 -> 58..62, etc.).

| Arm | Flicker excess | Detail (src 1.613) | fps | Card VRAM peak MB (base) |
|---|---|---|---|---|
| GPEN 256, live config (shipped) | **0.1039** | 1.692 | 7.89-8.28 | 7,992 (2,952) |
| No restorer | 0.1118 | 1.676 | 8.63 | 6,939 (2,557) |
| CodeFormer w 0.55 | 0.1269 | 1.727 | 6.87 | 8,135 (2,572) |
| CodeFormer w 0.8 | 0.1209 | 1.734 | 6.52 | 8,483 (2,908) |
| GFPGAN | 0.1096 | 1.704 | 6.33 | 8,720 (2,646) |
| GPEN 512 | 0.1078 | 1.721 | 6.62 | **9,544** (2,628) |
| Restore Ultra | 0.1003 | 1.570 | 7.42 | 8,652 (2,561) |
| UltraMax, before (freq split on) | 0.1453 | 1.744 | 7.50 | 9,025 (2,606) |
| **UltraMax, shipped (freq split off)** | **0.1189** | 1.715 | 6.90 | 9,342 (2,978) |

- **VRAM:**
  - Every peak is card-wide and includes 2.6-3.0 GB used by other processes before the render.
  - The worst case, GPEN 512 at 9.54 GB, is under the 10.5 GB gate.
- **Model switching** (`app/tools/stage5_switch_probe.py`):
  - Six back-to-back 40-frame renders in one process switched enhancer and swapper.
  - Card memory after each render: 1,724 / 1,758 / 1,776 / 1,843 / 1,781 / 1,781 MB. Memory is freed between jobs and does not grow.
- **Regression benchmark:**
  - The Stage 4 compositing keys changed the signature, so there was no stored baseline.
  - I recorded this tree as the baseline, then ran HEAD (6047b99, the changes stashed) against it.
  - Result: **PASS, face SSIM 1.0, face PSNR 100 dB, fps 9.75 -> 9.81**. The live output is bit-identical to before Stage 5.

### 8.3 Requirement verdicts

**1a. Warp-space restoration: already true, so no change.** There is one restorer call site, `ProcessMgr.process_face` -> `p.Run(_fs, _enh_face, enh_input)`. It is given the aligned swap crop, which is the same smoothed alignment `M` the paste inverts. Every `Enhance_*.Run` resizes that crop to its native size (512 for CodeFormer / GFPGAN / GPEN 512). None of them sees a detector box.

**1b. Flow-guided residual blending: built as an option (`ROOP_HF_FLOW_BAND=residual`), measured worse, default unchanged.**
- **What already existed:** `HighFrequencyFlowStabilizer` (`temporal_smoother.py`) already does what the requirement describes:
  - flow-warps (DIS) the previous frames' high band into the current crop;
  - blends three frames with a temporal bilateral;
  - releases on a forward-backward cycle mask and a photometric mask, which are the motion and occlusion alpha.
- **What was added:** with `base=` it carries the restorer residual `restored - swap` instead of `crop - blur(crop)`.
- **Measured:** GPEN 256 0.1100 vs 0.1039; CodeFormer 0.1273 vs 0.1269. The residual band lets the swap's own high band pass unfiltered.
- **Fixed:** the filter's summary under-counted. Each scene cut called `reset()` on a block clone whose counters are shared, so a 364-face run reported "applied 8/8". It had run on 457/476 faces.
  - `flush_state()` now clears the history only, in `scene_detector.flush_pipeline_temporal_buffers` and the ProcessMgr cut loop.
  - `reset()` still clears everything.
  - The same split was applied to `AdaptiveLandmarkSmoother`.

**UltraMax flicker: fixed by turning a Stage 4 default off.**
- **Cause:** with UltraMax, `FrequencySplitEnhancerStabiliser` smoothed only the low band and passed the current frame's high band through. That is exactly where UltraMax's pore and lash boil lives.
- **Measured:** frequency split off: 0.1453 -> 0.1189 (-18%), detail -1.7% (1.744 -> 1.715, still above the source's 1.613).
  - The realism pass off: 0.1375.
  - HF weight 0.4: 0.1416.
- **Default:** `_enhancer_freq_split_enabled` now defaults off for every restorer; `ROOP_ENHANCER_FREQ_SPLIT=1` brings it back.

**CodeFormer: not fixed. Its remaining excess is inside the model.**
- **The enhancer stabiliser releases on most blends:** 85.8-89.9% at "structure released", because CodeFormer redraws coarse structure every frame.
- **Guided release, built then removed:** structure release read from the restorer's input (the swap crop) instead of its output. A unit test showed it smooths a hallucinated feature and passes a real mouth opening. On the gate it changed nothing: CodeFormer 0.1266 vs 0.1269, UltraMax 0.1437 vs 0.1453, GPEN 256 0.1047 vs 0.1039, Restore Ultra 0.1002 vs 0.1003.
  - So on this footage the release is not what keeps CodeFormer's excess; what does is unverified.
  - It was removed rather than shipped as an inert flag.
- **Fidelity:** w 0.8 gives 0.1209 vs 0.1269 at w 0.55, with more detail (1.734 vs 1.727). That is a user choice, so the default was not changed.

**1c. Per-region restorer weights: built, default neutral.**
- **Mechanism:** `roop/restore_regions.py` with the settings `restore_eye_weight` / `restore_mouth_weight` / `restore_skin_weight` (default 1.0; v2 Fine-tune, shown with a restorer).
  - The pasted crop is `swap + W * (restored - swap)`.
  - Eye and mouth ellipses come from the crop's 5 keypoints, feathered (σ 0.06 × eye distance).
  - All 1.0 computes nothing.
- **Tests:** `test_stage5_restore_regions.py` (7).
- **Measured:** skin 0.7 = flicker 0.1100 vs 0.1039, so lowering the skin weight does not reduce flicker on this clip. It is an appearance control.

**1d. Ordering: verified, with one difference on the legacy path.**
- **RealityUX / Stage 4 compositor (the default):** swap -> restore -> region weights -> enhancer stabiliser -> HF stabiliser -> paste_upscale: blend -> `crop_grade` (colour and lighting) -> `camera_match` (acuity, deficit grain) -> `laplacian_blend`. This is the requested order.
- **Legacy masks (no compositor):** a colour transfer also runs BEFORE the restorer, as well as `color_match_after_enhance` after it. Grain is added by `apply_merger_post`, absolute rather than deficit. Not changed: it is not the default path, and moving it changes every legacy output.
- **Test:** `test_stage5_restore_order.py` (3) pins both orders and that Stage 4 skips the legacy colour and grain.
- **UltraMax's realism pass** adds grain and local colour inside the restorer, before the temporal filters. On the legacy path with merger grain on, that grain is added twice (not measured).

**2a. One versioned trajectory record: partly built.**
- `TrajectoryCache` (`FORMAT_VERSION 1`) already carries track id, smoothed `M` / `M_inv` and pose per face row.
- Stage 1's active ranges now ride in the same record, in the rows' absolute frame base: `meta['active_ranges']`, `None` = whole window. The checkpoint entry `save()` returns carries them. Test: `test_trajectory_cache.py -k active_ranges` (2).
- **`swap_weight` has no producer:** it is only read at `procmgr_masking.py:891`, so there is nothing to cache.
- **Stage 3 does not read the trajectory record:** it reads the pre-pass faces directly (`test_stage3_does_not_read_it` pins this). Making it the single hand-off is a larger change than this gate needed.

**2b. Frame-index parity: verified.** 0/500 stamp-misaligned and 0 source stamp errors on every arm. Every frame ±2 around each range's start, middle and end decoded as itself. 0 swaps outside the ranges and 150/150 + 200/200 inside. Stage 1 <-> Stage 2 parity was already enforced by `stage2_plan.check`. The clip is CFR; VFR was not re-tested here (see the release sign-off memory: VFR was fixed 10-27).

**3a. `ModelMemoryManager`: not built. The existing pieces were measured instead.**
- `vram_governor.admit()` budgets each job before any session is built: swapper, detector, masks, enhancer, swap batch and NVDEC surfaces.
- It holds the projected peak under 90% of the card and the user margin (1.5 GB), stepping down the batch, pool widths and GPEN size.
- Processors dropped from the options are `Release()`d in `initialize`, and `core.release_resources` calls `torch.cuda.empty_cache()` at job end.
- Measured peaks stay under 10.5 GB for every restorer, and memory returns to baseline between jobs.
- A separate manager with a fixed 9.5 GB cap would duplicate this and would not be per-card.

**3b. 3-thread ring: already exists. Separate CUDA streams: not built.**
- The ring is reader (`read_frames_thread`, NVDEC) -> worker pool -> writer (`write_frames_thread`, NVENC `-rc vbr -cq 14 -preset p5 -tune hq`).
- With and without `-b:v 0` the gate encode was identical (8.78 Mbit/s, 51.16 dB), so grain is not bitrate-capped.
- Separate H2D / compute / D2H streams were not built: Stage 3 is GIL-bound, not copy-bound (GPU 33-51% busy in the 12-08 profiles; 38% mean in this regression run).

### 8.4 Not done

- **RTX 3060:** no run.
- **Acceptance length:** the gate is 500 frames as specified, not the repo's 600-frame acceptance length.
- **Not re-tested here:** VFR sources; the legacy-path double grain with UltraMax.
- **Carried over from the Stage 0 plan's Stage 5:**
  - `UltraMaxCudaSlot` finite-check ordering;
  - uniform restorer bypass;
  - dual-restorer clarity path;
  - LivePortrait / HiFace wrinkles.

---

## 9. Stage 5B — Region expression restorer and dual restorer (2026-12-14)

*Brief: a LivePortrait expression restorer with per-region controls (eyes / brows / lips factors, `relative_position` anchoring, eye retargeting and normalisation, neutral factor 1.10, One-Euro smoothing of the driving keypoints) and a two-slot restorer chain with `expression_pipeline_position` (`beginning` / `after_first_restorer` / `after_second_restorer`), inside the Stage 5 VRAM cap.*

### 9.1 What existed and what was built

- **Existed:** `roop/processors/Expression_LivePortrait.py`, a working LivePortrait restorer (appearance / motion / warping / stitching, plus the eyelid MLP and 203-point landmarker on demand), lazily built by `ProcessMgr._expression_restorer()` only when a run asks for it. Its controls were one strength with a region choice (all / lips / eyes), gaze follow and blink sync. It always ran after the restorer and both temporal stabilisers. There was one restorer slot, and nothing chained restorers.
- **Built:**
  - `roop/expression_restorer.py`: `ExpressionConfig` (the 14 settings and their clamps), `region_delta`, `normalize_eye_ratio`, `DeltaSmoother` (per-track One-Euro, `roop/one_euro.OneEuroFilter`, the filter Stage 2 uses for landmarks), `ExpressionPlan`, `composite_mask` / `composite`, `chain_slot`.
  - `Expression_LivePortrait.infer(plan=...)`: the region path. Per-region delta × `neutral × factor`, every other keypoint 0; optional eyelid MLP toward the (normalised) target opening; **no stitching**.
  - `ProcessMgr._restore_expression`: one entry point for both paths. The legacy controls are unchanged when the region restorer is off.
  - **Restorer chain.**
    - `restorer_2` (`roop/core.enhancer_plugin`, `get_processing_plugins`); restorer 2 is fed restorer 1's output, re-aligned and rescaled.
    - The expression runs at the head of the chosen restorer's turn.
    - When it runs between two restorers, the restorer post-steps (dark guard, Restore Ultra's recombine, far-eye damping, region weights) and the HF stabiliser's residual base take the expression-carrying chain as "the swap" (`_swap_ref`).
  - **Budget:** `vram_governor` now budgets restorer 2 and LivePortrait. Neither was counted before; the LivePortrait gap predates 5B.
  - **Settings:** settings / API / v2 Fine-tune ("Expression restorer (regions)" group, "Second restorer") and the v1 defaults.

### 9.2 The gate: `app/tools/stage5b_expression_gate.py`

- **Clip** (`.pinokio-sessions/stage5b/stage5b_expression_clip.mp4`, 1280x720, 25 fps CFR, built once): film talking close-ups with eye movement, long side glances, fast head turns with a hand at the face, and the `expression/*_3` (blinks, a wink, a laugh, brow raises) and `*_4` (tongue, smiles, brow raises) clips. 714 frames, 709 graded faces (target faces under 100 px wide are not graded; a cut inside the first film segment made 5 frames tiny).
- **Render:** the Stage 5 gate's (`render_all_faces`): the live config (hyperswap, GPEN 256, RealityUX) through the real batch path, all faces, the regression source.
- **Grading:** target and output are cropped with the TARGET's alignment and read with LivePortrait's 203-point landmarker.
  - Eye opening: error, correlation, blink hit at < 0.15, and the lag that best aligns the two series (0 for every arm).
  - Pupil position along the eye axis.
  - Lip opening.
  - Mouth position (px, 224 crop) and mouth slide (the frame-to-frame change of the mouth's position, output vs target, px).
  - **TFI** = motion-compensated high-band change in the face box, output over target.
  - Identity to the source (buffalo_l cosine).
- **Determinism:** two renders of the same config (`base`, `nb_r1`: the restorer-bypass option had no effect) gave identical metrics.

### 9.3 Results (RTX 4070 12 GB, `--threads 20`)

| arm | fps | card peak MB | lid err | blink hit | pupil corr | lip corr | mouth pos px | slide px | id | TFI |
|---|---|---|---|---|---|---|---|---|---|---|
| plain swap (GPEN 256) | 11.74 | 7748 | 0.108 | 0% | 0.917 | 0.795 | 1.83 | 0.246 | 0.670 | 1.508 |
| legacy blink sync | 6.36 | 9370 | **0.022** | **93%** | 0.911 | 0.797 | 3.25 | 0.245 | 0.653 | 1.581 |
| region, brief defaults (relative on, stitching) | 9.38 | 9114 | 0.058 | 88% | 0.923 | 0.780 | 4.12 | 0.356 | 0.574 | 1.663 |
| … smoothing off | 9.20 | 9178 | 0.058 | 88% | 0.925 | 0.780 | 4.12 | 0.427 | 0.575 | 1.741 |
| … eye normalise on | 8.85 | 9345 | 0.050 | 88% | 0.924 | 0.781 | 4.12 | 0.354 | 0.576 | 1.663 |
| … no stitching | 9.14 | 9080 | 0.056 | 86% | 0.926 | 0.788 | 2.96 | 0.343 | 0.580 | 1.646 |
| … no stitching, relative off | 9.04 | 9180 | 0.056 | 86% | 0.922 | 0.805 | 2.04 | 0.258 | 0.584 | 1.575 |
| … + region composite | 9.02 | 9130 | 0.056 | 86% | 0.921 | 0.802 | 2.03 | 0.254 | 0.586 | 1.542 |
| **shipped defaults** (+ position `beginning`) | 8.99 | 9381 | 0.047 | 88% | 0.937 | 0.788 | 1.62 | 0.245 | 0.623 | 1.524 |
| GPEN 256 + Restore Ultra, no expression | 7.73 | 9117 | 0.105 | 0% | 0.932 | **0.855** | 1.56 | 0.223 | **0.687** | **1.407** |
| … + expression `beginning` | 7.31 | 9997 | 0.047 | 88% | 0.936 | 0.838 | **1.39** | **0.221** | 0.631 | 1.443 |
| … + expression `after_first_restorer` | 7.34 | 9913 | 0.068 | 83% | 0.922 | 0.813 | 1.99 | 0.234 | 0.593 | 1.424 |
| … + expression `after_second_restorer` | 7.31 | 9953 | 0.045 | 92% | 0.918 | 0.831 | 1.63 | 0.230 | 0.621 | 1.475 |
| … `after_first_restorer` before the `_swap_ref` fix | 7.43 | 9850 | 0.101 | 6% | 0.921 | 0.898 | 1.55 | 0.233 | 0.677 | 1.416 |

Card peak is the whole card. About 2.4 GB of it was used by other programs before each render, so the render's own share was at most about 7.6 GB.

### 9.4 Requirement verdicts

- **Eyes, brows and lips factors, and the neutral factor:** built, with the brief's ranges and defaults. Each region moves only its keypoints (unit test); the brow set (1, 2) and the eye/lip sets come from a perturbation probe of the 21 implicit keypoints (module docstring).
- **Blinks: met.** Blink hit 0% → 88%; lid error 0.108 → 0.047; lag 0 frames. Legacy blink sync is still better on lids (0.022, 93%) and kept.
- **Gaze: met (small).** Pupil correlation 0.917 → 0.937.
- **Mouth slide: met.** With the shipped defaults the mouth moves over the face no more than in the plain swap (0.245 vs 0.246 px/frame), and sits closer to the target's (1.62 vs 1.83 px). With the brief's defaults it was 0.356 / 4.12. Two causes were found and removed:
  - **LivePortrait's stitching.** A zero-change pass moved the mouth 1.09 px and the eyes 0.96 px; without stitching, 0.06 / 0.05 px (an ad-hoc probe on 178 faces of the gate clip, not kept).
  - **Relative anchoring.**
- **`relative_position` anchoring: built, OFF by default.** It measured worse on every mouth number: slide 0.258 → 0.343, position 2.04 → 2.96 px, TFI 1.575 → 1.646. The anchor keypoints (cheeks, temples) move with a smile.
- **`retargeting_eyes` / `normalize_eyes` (0.40 / 0.45):** built. Normalise lowered lid error 0.058 → 0.050 at −6% fps. Both are off by default, as the brief makes them optional.
- **One-Euro smoothing: met.** Turning it off raised slide 0.356 → 0.427 and TFI 1.663 → 1.741. It is per track, re-seeds at gaps and cuts, and the render summary prints the counts.
- **Dual restorer and the three positions: built and measured.**
  - **The default is `beginning`, not the brief's `after_first_restorer`.** `beginning` won on identity, lids, gaze and mouth position with one restorer and with two.
  - `after_first_restorer` lost every blink until `_swap_ref`: Restore Ultra's recombine took its low band from the expression-less swap.
- **VRAM: met.** LivePortrait loads only when enabled (unchanged). Card peak ≤ 10.0 GB with two restorers + LivePortrait, about 7.6 GB of it the render's own; the Stage 5 bar is < 10.5 GB card.
- **TFI ≤ 1.15× native: NOT met, and not by the plain swap either (1.508).** The swap + GPEN 256 already flickers 1.5× the target in these face boxes. The expression restorer adds about 1% (1.508 → 1.524 at the shipped defaults); a second restorer lowers it (1.407). Reaching 1.15 is a swap/restorer flicker problem (Stage 5 territory), not a 5B one.
- **Identity cost:** 0.670 → 0.623 at the shipped defaults (−0.047; −0.096 at the brief's). Compositing the render over only the moved regions recovered just 0.002, so the cost is the expression itself on the source face, not the re-render. **The feature is off by default.**
- **Old configs:** bit-identical. The regression benchmark gave face SSIM 1.0 and PSNR 100 dB against the Stage 5 baseline (fps 9.75 → 9.82), and the legacy expression path is unchanged (its 17 tests pass).

### 9.5 Not done

- **RTX 3060:** no run. **VFR:** the gate clip is CFR.
- **Identity:** no identity-preserving variant (e.g. a lower lips factor by default). The factors are user controls, and only the brief's values were measured.
- **Gaze:** the pupil metric is a dark-iris centroid on the target's eye axis, a proxy. No gaze model was used.
- **Restorers:** only GPEN 256 + Restore Ultra was measured as a pair. The same network twice (e.g. GPEN 256 + GPEN 512, which share one processor) is refused with a log line.

---

## 10. Stage 6 — A-tier controls and the Diagnostic View in React UI 2.0 (2026-12-14)

*Brief: one-click quality presets, then expert accordions wired both ways for every A-tier engine control; a preview inspector with Final / Split Wipe / Mask Overlay / Tracker & Pose HUD; every control mapped to a live config field, and no dead control. Addendum: extend the existing canvas stack (no rebuilt tools), turn the timeline's chapter markers into Scene Parameter Keyframe Markers, expose Stage 5B (expression regions and position, second restorer), per-region RGB and the DFM selector, and keep React UI 2.0 fully offline.* The Stage 0 plan's Stage 6 items (optical-flow motion blur, `temporal_compositing` / `temporal_quality`) were not part of this brief and stay open.

### 10.1 What the brief assumed and what is true

- **No `SwapPipelineConfig` exists in code.** It is a class in `A_TIER_ARCHITECTURE_SPEC.md` only. The live config is `app/settings.py` `Settings`, read and written by `GET/POST /api/settings` and stored per profile by `/api/profiles`. Every control maps to a `Settings` attribute. The UI's typed registry stands in for the spec's model: `react-ui-v2/src/engine/atier/controls.ts`, exported to `controls.generated.json` for the Python test.
- **Settings do not travel over the WebSocket.** `/ws` carries telemetry only. The two-way path is HTTP: the store's debounced `POST /api/settings`, `GET /api/settings` on load, and profiles. No settings channel was added to the socket.
- **Multi-angle source upload existed.** `/api/source/add-folder` builds one pose-aware FaceSet (`source_gallery.add_reference_folder`). The A-tier panel reuses it (`addSourceSet`) and adds no new route.
- **Split wipe, alpha blend, diff map, loupe and the paint/erase brush were kept as they are** (addendum). The two new modes are layers in the same viewport stack: the mask overlay sits under the reticles, the HUD under the guides, and both under the brush editor.

### 10.2 Control map (spec name -> `Settings` key -> reader)

Each row's reader is named in the registry's `reads` field. `test_every_named_reader_exists` fails if a `path:Symbol` reader is missing from its file.

| Section | Spec control | Settings key | Notes |
|---|---|---|---|
| Detection | Detector fallback | `detector_scale_pyramid` | on `auto`, off `none` (single 1.0 pass) |
| | Acquire / Hold hysteresis | `max_face_distance` / **`track_hold_distance`** (new, ROOP_SELECTED_HOLD) | hold < acquire refused (API 400, UI repairs); 0 = hold off |
| | Occlusion grace frames | **`occlusion_grace_frames`** (new, ROOP_TRACK_OCC_ABSORB_MAX) | 0-45, default 15 |
| | Multi-angle source | `/api/source/add-folder` + `use_source_bank` | |
| Temporal | One-Euro min cutoff / beta | `stabilize_min_cutoff` / `stabilize_beta` | |
| | Bidirectional pre-pass | `prepass_landmark_filter` | on `zero_phase`, off `adaptive` |
| | Optical-flow mask stabilization | `stabilize_mask`, `stabilize_mask_strength`, `mask_flow_warp` | |
| Geometry | Identity / shape blend | `swap_identity_strength` | |
| | Extreme-yaw safeguard | **`far_cheek_feather`** (new, ROOP_FAR_CHEEK_FEATHER) | now also scales the Stage 4 taper (`mask_engine.anatomy`) |
| | TRT mixed-precision indicator | read-only: `/api/meta` provider + `trt_precision` | |
| Masking | XSeg / BiSeNet regions | `occluder_size`, `preserve_hair` / `_glasses` / `_inner_mouth` (hybrid); `enable_xseg_occlusion` (other paths) | |
| | Erode / blur / border | `mask_erode_dilate`, `mask_gaussian_blur`, `mask_fade_{top,bottom,left,right}` | |
| | Color transfer | `stage4_color_mode` | the engine's CHOICES (DFL_MKL, HM_MVGD_CFG, RCT, SOT + LAB_Reinhard, IDT, none) |
| | Laplacian pyramid blend | `compositing_mode` | on `multiband`, off `soft_alpha` |
| | Lighting / grain / motion blur | `stage4_lighting_strength`, `stage4_grain_strength` (hybrid) or `merger_grain_match` (other), `merger_motion_blur` | |
| Restoration | Restorer blend | `blend_ratio` | |
| | Temporal residual lock | `stabilize_hf_texture` + `_weight` | |
| | Eye / mouth priority | `restore_eye_weight` / `restore_mouth_weight` (+ skin) | |
| Expression (5B) | Eyes / brows / lips, position, restorer 2 | `expression_*_factor`, `expression_pipeline_position`, `restorer_2` | the same keys as Fine-tune; both write one store |
| Grading | Per-region RGB | `grade_{skin,eyebrows,lips,hair}_{red,green,blue}` | hybrid only |
| | DFM model | `swap_model` = `dfm:<name>` | lists `/api/meta` swap models; says "none installed" otherwise |

**Gates.** A control whose path the current pipeline does not read is hidden, and the accordion says how many are hidden. The gate rules match `fineTuneSpec.js`. For example, the hybrid compositor zeroes `merger_grain_match` and never reads `color_match_after_enhance`, so in hybrid mode the stage-4 grain control replaces it.

**Presets** (`ATIER_PRESETS`): `Realtime Preview`, `A-Tier Cinema` (marked default; the shipped measured defaults), `Extreme Angle / Heavy Occlusion` (pyramid on, acquire 0.80 / hold 1.05, grace 30, pose-matched source, zero-phase pre-pass, mask stabilisation 0.7), `Ultra Fast Batch`. The restorer names in a preset are checked against `/api/meta` before they are applied. Saved profiles carry every A-tier key (`presets.js` PRESET_KEYS).

### 10.3 Dead-control audit

- **Before:** in hybrid mode (RealityUX + non-legacy compositor) two existing Fine-tune controls changed nothing. `merger_grain_match` is zeroed and `color_match_after_enhance` is never read. Fine-tune now hides both there (`fineTuneSpec.js`).
- **Before:** `ROOP_FAR_CHEEK_FEATHER` reached only the legacy paste. The Stage 4 taper ignored it. Now `mask_engine.anatomy` scales by it; 1 (the default) gives the old call exactly.
- **Before:** the hold distance and the occlusion grace were import-time constants. Now they are read at use time, from `procmgr_runtime.selected_hold_dist()` / `track_occ_absorb_max()` (LIVE_ENV_SETTINGS). Their defaults equal the old constants.
- All 142 existing Fine-tune / Look keys were grepped: each has an engine reader.

### 10.4 Diagnostic View

- **Backend:** `app/roop/preview_diagnostics.py`.
  - `/api/preview` with `diagnostics: true` installs a `DiagnosticSink` for that one `live_swap`.
  - `ProcessMgr.process_face` records each painted face right after the paste: the matrix, the final alpha (brush and roto included), XSeg carve `boundary*(1-xseg)`, parser preserve `boundary*(1-semantic)`, the brush, the identity distance, the track id and the synthetic (gap/coast/occlusion) flag.
  - Nothing is recomputed, so the overlay is the matte the paste used.
  - Renders and ordinary previews never install the sink; the hook costs one attribute read per face.
- **Response field:** the answer is `preview_diagnostics`. The response's `diagnostics` key already belongs to the selection echo (`_selection_response_fields`), and it hid the first version on the live backend. The mock had no echo, so the mock e2e passed.
- **Distance and lock state:** the distance is the identity gate's: the face against the closest captured angle of the selected person bound to its source (`_ada.identity_distance`, on the AdaFace scale when AdaFace drives identity). The first version measured against the source photo, which is another person: a correctly swapped face read `OUT, sim -0.09`. Now it reads `ACQUIRED, sim 0.857` on the live run, and the source similarity is shown separately.
  - **States:** ACQUIRED (distance <= acquire), HELD (<= hold), GRACE (a synthetic track face), UNGATED (all faces / all input: no identity gate), OUT (gated, but past both or not computable), NOT_SWAPPED (detected, not painted).
- **Landmarks:** the HUD draws the detector's raw 5 points (hollow) and the points the swap aligned with (filled). In a render the aligned points are the smoothed ones. In a single-frame preview they usually equal the raw points, since there is no track history.
- **UI:**
  - The inspector bar is `Final / Wipe / Mask / Tracker` on the viewport, and Wipe is the existing compare wipe.
  - The mask overlay is green swap, red XSeg carve, blue parser-preserved, magenta brush.
  - Each HUD box is coloured by lock and shows track, person, source, lock, similarity, distance, and yaw/pitch/roll from `solve_pose_5pt`.
  - A legend gives the thresholds, plus the reason when no layers exist (a non-hybrid mask path).

### 10.5 Scene Parameter Keyframe Markers

- **Markers:** each scene start from `/api/target/timeline_tracks` `scene_cuts` (plus frame 1) is a diamond in a lane under the filmstrip, clear of the In/Out handles.
- **Scene panel:** a marker opens its scene. Four parameters each choose Clip / Lock / Interp:
  - **Lock** writes a scene override over exactly `[cut, next cut)` (`timeline/overrides.js`).
  - **Interp** writes a curve key at the scene's first frame (`curves/curveModel.js`), and the value eases to the next keyed scene.
  - The two are exclusive per parameter and scene.
- **The four parameters:** mask erosion `mask_erode_dilate_radius`, colour mode `stage4_color_mode` (lock only: an enum), expression factor `expression_neutral_factor`, similarity threshold `max_face_distance`.
  - **Similarity writes the payload's `face_distance`.** The engine reads that name, not `max_face_distance`.
  - **Bypass still wins** over a similarity lock.
- **Nothing new in the engine.** Both mechanisms already rendered (one queued piece per override, stepped pieces per curve) and previewed through `settingsAtFrame`. React UI 1.0's override inspector and curve editor list the new fields too.

### 10.6 Verification

All runs: RTX 4070, 2026-12-14.

| Gate | Result |
|---|---|
| `npm run typecheck` (`tsc --noEmit`, React UI 2.0) | PASS |
| `npm run build` (React UI 2.0, and 1.0 for the shared override / curve models) | PASS |
| `npm run atier:check` (generated registry current) | PASS |
| `npm run verify:offline` (new; src, public, index.html and the dist bundle) | PASS: 161 files, no external URL. Allowed: XML namespace ids and React's error-text link, neither fetched |
| `app/tests/test_stage6_atier_controls.py` | 20 pass. Every one of the 55 controls round-trips through `save_settings` -> config.yaml -> a fresh `Settings`; defaults equal the UI's; every named reader exists; select options are engine CHOICES; presets in range with hold >= acquire; hold < acquire refused; env readers; the far-cheek scale; the diagnostics maths |
| `scripts/verify-atier-roundtrip.mjs` against a live backend | **59 round-trips OK** (55 controls + 4 preset profiles). The user's config values were unchanged; the file was restored byte for byte |
| `app/tests/acceptance_stage6_diagnostics.py`, live backend, `single/s1.mp4` | All pass. Diagnostics leave the swap bit-identical (max diff 0); overlay frame-sized with 74.8% green in the face box and nothing outside; XSeg carve 11455 px, parser preserve 836 px (inner mouth); all faces -> UNGATED; selected face -> ACQUIRED sim 0.857; legacy mask -> HUD without layers |
| `.render-check/render-stage6.mjs` (new) + v2fx + studio | PASS (34 Stage 6 checks) |
| React UI 1.0 `test:render-checks` | PASS. `render-stage25-logic` now expects the 8 curves |
| React UI 2.0 Playwright (mock) | **81/81 pass** incl. new `e2e/stage6.spec.js`. It found that a frame-1 marker under the In handle could not be clicked, so the markers moved to their own lane |
| `check_api_mock_parity.py` | OK |
| Regression benchmark | **PASS, bit-identical** to baseline 20261214-000114: face SSIM 1.0, PSNR 100 dB, fps 9.75 -> 9.46 (noise). Run before the last hook edit, which only runs with the sink installed |
| Full pytest suite | 7552 passed, 50 failed (30m 44s). **5 were mine, all fixed**: a silent `except` in the diagnostics hook (now reported), the three new env keys missing from `ADDED_AFTER_REGISTRY`, and `diagnostics` not listed as preview-only. Those 4 files rerun: 48 pass. **The other 45 fail identically at HEAD baaf42c:** 44 `test_ui_preset_recipes` subtests (Stage 4 v1 UI defaults name keys `settings.py` lacks, noted at 0b3ea93) and `test_detection_interaction_improvements` (opens `app/roop/face_util.py` relative to the cwd). The whole suite was not rerun after the 5 fixes |

### 10.7 Not done

- **RTX 3060:** no run.
- **Presets:** not render-measured as presets. Their values are the Stage 1-5 measured defaults or the documented ranges.
- **GRACE and smoothed landmarks** show only on track faces. A one-frame preview has no track history, so it mostly shows ACQUIRED / HELD and raw = aligned points.
- **The live Diagnostic View was proven over HTTP and on the mock in the browser.** It was not clicked through in a browser against the live backend.
- **WebSocket:** no settings channel (see 10.1).
- **Stage 0 Stage 6 items:** optical-flow motion blur and the `temporal_compositing` / `temporal_quality` fixes are untouched.

### 10.8 Modified files

- **Backend:**
  - `app/roop/preview_diagnostics.py` (new), `app/roop/globals.py`, `app/roop/ProcessMgr.py` (diagnostics hook; hold read live)
  - `app/roop/procmgr_runtime.py` (`selected_hold_dist`, `track_occ_absorb_max`), `app/roop/procmgr_tracking.py`, `app/roop/mask_engine.py` (far-cheek scale)
  - `app/settings.py` + `settings.schema.json` (3 settings), `app/api.py` (ranges, hysteresis 400, `preview_diagnostics`)
- **React UI 2.0:**
  - New: `src/engine/atier/controls.ts` + `controls.generated.json`, `src/studio/panels/ATierPanel.jsx`, `src/studio/preview/Diagnostics.jsx`, `src/studio/SceneMarkers.jsx`
  - Edited: `Studio.jsx`, `Viewport.jsx`, `Timeline.jsx`, `Tools.jsx`, `engine/studio.js`, `engine/presets.js`, `panels/uiStore.js`, `panels/fineTuneSpec.js`, styles
  - Scripts (new): `scripts/atier-export.mjs`, `verify-atier-roundtrip.mjs`, `verify-offline.mjs`
- **Shared with React UI 1.0:** `timeline/overrides.js` (colour mode, expression factor, similarity; `payloadKey`), `timeline/OverrideInspector.jsx`, `curves/curveModel.js` (3 curves)
- **Mock:** `react-ui/mock-server/server.ts` (`preview_diagnostics`)
- **Tests:**
  - New: `app/tests/test_stage6_atier_controls.py`, `app/tests/acceptance_stage6_diagnostics.py`, `react-ui-v2/.render-check/render-stage6.mjs`, `react-ui-v2/e2e/stage6.spec.js`
  - Edited: `react-ui/.render-check/render-stage25-logic.mjs`

---

## 11. Stage 7 — Automated Verification Harness, Zero-Regression Audit & Sign-Off (2026-12-14)

**Status:** **ALL STAGES COMPLETE** (RTX 4070 validated; physical RTX 3060 Laptop benchmark remains pending hardware availability per `OPTIMIZATION_PLAN.md`). Full report: `docs/A_TIER_VERIFICATION_REPORT.md`.

### 11.1 Summary of Stage 7 Changes
- **Automated Verification Suite (`scripts/verify_a_tier_swap.py`):** Evaluates Swap Continuity, DIS-compensated TFI (L1 / HF / SSIM-delta), Outer-6px Boundary Seam gradient excess, CIE LAB Delta-E (adjacent cheek/neck and swap-vs-target skin), Extreme-Pose Survival (35°–75°), REALY-style region alignment (`forehead`, `nose`, `mouth`, `cheek` across frontal `<35°` and profile `45°–75°`), NVML 50 ms peak VRAM, sustained FPS, pre-scan/main-render frame parity, and Distributed GOP Chunk Boundary Continuity (`distributed_render` 3-chunk `halo=12` splice check).
- **Distributed Sliced Automation Unlock (`app/roop/distributed_render.py`):** Replaced `ValueError` refusal in `_project_for_chunk` with timecode-offset slicing and boundary interpolation for `keyframes`, `fidelity_ramps`, `mask_parameters`, and `timeline.scene_cuts`/`markers` (`test_chunk_project_slices_automation_and_scene_cuts_with_halo_offset` + live 3-chunk GOP seam run).
- **Zero-Regression Audit Fixes:**
  - `app/roop/processors/Mask_Clip2Seg.py:68`: Added `cv2.cvtColor(img1, cv2.COLOR_BGR2RGB)` before ImageNet RGB normalization.
  - `app/roop/xseg3_optimizer.py`, `app/roop/processors/Mask_XSeg3.py`, `app/roop/procmgr_masking.py`: Added `_kps_in_crop(kps, M)` and propagated affine `M` into `Mask_XSeg3.Run`, `XSeg3MaskCache`, and `refine_xseg3_mask` so full-frame keypoints transform accurately into crop space.
  - `app/roop/processors/Enhance_GPEN256Pro.py:765`: Replaced silent `except Exception: pass` with `_swallowed(...)`.

### 11.2 Verification Summary (all run after final code edits)
- `scripts/verify_a_tier_swap.py` on `single/s7.mp4` (600f) and `angle.mp4` (381f + 3-chunk GOP test): 0 NaN/black frames, VRAM peak `7.71–7.73 GB < 10.5 GB`, extreme-pose survival `100.0%` (`142/142` and `48/48`), boundary seam excess `0.761–1.075 <= 2.5`, swap-vs-target-skin Delta-E `1.043–1.387 < 4.0`, GOP seam test `PASS` (0 timeline errors, 0 flicker spikes, 0 track-ID resets, 100% continuity).
- Regression benchmark: **PASS** (`300/300` changed, `face SSIM mean 0.9784 / min 0.9507`, `9.81 fps` vs `9.75 fps`, VRAM peak `8048.1 MB`).
- Stage 1–7 + core pytest suites: **314 passed, 6 subtests passed**.
- `app/tests/test_standalone_install.py`: **5/5 OK**.
- `scripts/verification/check_api_mock_parity.py`: **OK**.
- `react-ui-v2`: `typecheck`, `build`, `verify:offline` (`161` files, `0` external URLs), `atier:check`, `test:render-checks`, and `test:e2e` (**81/81 passed**) all green; `react-ui` `verify:offline` **PASS** (`19` files, `0` external URLs).

## 12. React UI 2.0 readiness pass: every P0 / P1 / P2 item of the audit (2026-12-14)

Source: `docs/REACT_UI_V2_READINESS_AUDIT.md`. Verification results are in 12.4.

### 12.1 P0 (blocking)

| Item | What was wrong | Change | Pinned by |
|---|---|---|---|
| Project Load returned 409 and Load did not restore settings | `project_load` ran the Resume validator and rewrote state on refusal | Only a missing input or unknown schema blocks a load; other differences are warnings. Saved settings are restored key by key; zones, pins, overrides, curves, markers and audio come back as `clip_fx` | `test_ui2_readiness_glue.py::Projects` |
| `runtime_identity` recorded the wrong restorer | read `cfg.enhancer`, which does not exist | request `enhancer`, then `selected_enhancer`; `restorer_2` added | same |
| No "split into N parts" in Batch | dropped in the v2 port | `splitSegmentJobs` + Batch control | render checks / e2e |

Segment filename collisions were already fixed before this pass (unique `.segments/<group>/seg_NNNN_start_end`). What was missing was creating splits (above) and seeing leftovers (below).

### 12.2 P1 (missing features and sync)

- **Colour grade and 3D LUT** (`studio/panels/GradePanel.jsx`). The sliders were not only unexposed: the render never read them (only `lut_path` / `lut_bake` reached ffmpeg). `roop/color_grade.py` now composes sliders and user LUT into one cube used by the preview, the video bake and still writes. `stereo_mode` has no render reader and is deliberately not exposed.
- **History apply** keeps request-named keys, zones, pins, audio and identity blend. Records from older builds are hydrated (`hydrateRun`), and a value of the wrong type is dropped instead of making the engine refuse the whole patch.
- **Distributed overlap** is the setting `distributed_halo_frames` (default 12).
- **`clip_timeline`** (overrides, curves, markers) is written into the project record.
- **A-tier / Fine-tune:** `tile_diffusion_*` and `temporal_smart_skip` controls; `dynamic_detail_strength` in the A-tier panel; dead `vfx_*` removed from `UI_SETTINGS` and both UIs.
- **Studio audio auditioning:** a sound toggle on the timeline follows playback and scrubbing and honours `audio_offset_ms`; `/api/audio/audition` decodes the clip or dub to a seekable WAV (`roop/audition.py`). Timeline playback now follows the clock (it played 30 fps clips at 32).
- **Stale `test_ui2_*` documentation:** a current-verification note on the ten `docs/development` files that name them.

### 12.3 P2 and the brief's UX items

- **Presets:** "modified" badge, the changed settings by name, and Reset to preset.
- **Accordions:** Detection & tracking; Temporal stabilization; Swapper, geometry & DFM; Hybrid masking & per-region RGB; Colour, lighting, wrinkle & grain; LivePortrait expression & dual restorer.
- **Viewport:** Compare as split wipe, alpha blend or difference; loupe 3.5x (default) or 8x; mask overlay brush layer yellow; Tracker HUD shows TensorRT vs CUDA fallback with downgrade and fallback counts.
- **Found while doing it:** the Quad "difference" pane brightened one image before subtracting, so identical pixels showed bright. Fixed, and its snapshot with it.
- **Markers:** M adds, [ and ] jump, move and delete; badges on the ruler. **Keys:** B toggles the mask brush.
- **Face Manager:** Frontal / Left / Right badges and counts; drag-or-list pairing of cast faces to captured people.
- **Models:** helper-model cards, `.dfm` import, TensorRT cache clearing.
- **Batch / Outputs:** per-job telemetry (dropped frames, fallbacks, average FPS, peak VRAM; a dash when unmeasured); leftover `.segments` cleanup.
- **Live:** fps / latency / VRAM pill and the "causal, no pre-pass" state (the engine already disabled the stabilisers).
- **System:** 14-section runtime report with TensorRT precision policy, GPU-path fallbacks and 12 GB headroom.
- **Errors and reconnect:** a missing model is named (the preview replaced it with "preview swap failed") and toasted once; settings edited while the engine is unreachable are sent when it answers.
- **Types:** `engine/types.ts`. The engine has no classes named `SwapPipelineConfig`, `KeyframeMarker`, `SwapPair` or `DiagnosticFrameMeta`; each type mirrors what crosses the API. `SwapPipelineConfig` is generated from `settings.schema.json` (`npm run types:check`).
- **Settings route** honours `?tab=` with `&q=`; bundle split under 500 kB; lint clean.
- **`verify-offline.mjs` changed:** it now skips `/*! ... */` licence banners in built CSS (Tailwind's names its home page). Nothing is fetched from it.

### 12.4 Verification (state when committed)

| Check | Result |
|---|---|
| `npm run lint`, `typecheck`, `types:check`, `atier:check`, `build`, `verify:offline` | PASS; largest chunk 496.82 kB |
| `npm run test:render-checks` | PASS |
| `npm run test:e2e` (mock backend) | 81/81, then the 6 new tests in `e2e/readiness.spec.js` 6/6 |
| `check_api_mock_parity.py` | OK (backend 209 routes, mock 164) |
| Targeted pytest (new glue file, project IO / load, identity audit, settings wiring, Stage 6, mock parity) | 98 passed |
| Full pytest suite | **not finished at commit time** |
| Live backend check of the new routes | **not run** |
| Regression benchmark (the still-write path in `ProcessMgr` changed) | **not run** |

Not verified: the `.dfm` adapter against a real DFM model; audition against a real backend; the new panels by eye at 1080p / 1440p.

### 12.5 Verified screens (mock backend, in the browser)

- **Studio:** presets and Reset, accordions, compare styles, loupe, B and M keys, audition track, LUT upload.
- **Models:** helper cards and `.dfm` import. **Face Manager:** swap pairs.
- **All ten screens** load without console errors (`e2e/screens.spec.js`).

### 12.6 Modified files

- `app/.gitignore`
- `app/api.py`
- `app/project_checkpoint.py`
- `app/roop/ProcessMgr.py`
- `app/roop/audition.py` (new)
- `app/roop/color_grade.py` (new)
- `app/roop/distributed_render.py`
- `app/roop/preview_diagnostics.py`
- `app/roop/project_io.py`
- `app/roop/runtime_state.py`
- `app/roop/stage_telemetry.py`
- `app/roop/virtualcam.py`
- `app/routes_dfm.py` (new)
- `app/routes_grade.py` (new)
- `app/routes_livecam.py`
- `app/routes_projects.py`
- `app/routes_queue.py`
- `app/settings.py`
- `app/settings.schema.json`
- `app/tests/test_stage6_atier_controls.py`
- `app/tests/test_ui2_readiness_glue.py` (new)
- `docs/CHANGELOG.md`
- `docs/development/CURRENT_STATE.md`
- `docs/development/KNOWN_ISSUES.md`
- `docs/development/SESSION_HANDOFF.md`
- `docs/development/UI2_CONTRACT.md`
- `docs/development/UI2_DESIGN_SPECIFICATION.md`
- `docs/development/UI2_FINAL_ACCEPTANCE.md`
- `docs/development/UI2_MIGRATION_PLAN.md`
- `docs/development/UI2_PREVIEW_VALIDATION.md`
- `docs/development/UI2_REGRESSION_REPORT.md`
- `docs/development/VALIDATION_MATRIX.md`
- `react-ui-v2/e2e/features2.spec.js`
- `react-ui-v2/e2e/readiness.spec.js` (new)
- `react-ui-v2/package.json`
- `react-ui-v2/scripts/types-export.mjs` (new)
- `react-ui-v2/scripts/verify-offline.mjs`
- `react-ui-v2/src/App.jsx`
- `react-ui-v2/src/engine/atier/controls.generated.json`
- `react-ui-v2/src/engine/atier/controls.ts`
- `react-ui-v2/src/engine/audition.js` (new)
- `react-ui-v2/src/engine/markers.js` (new)
- `react-ui-v2/src/engine/payload.js`
- `react-ui-v2/src/engine/presets.js`
- `react-ui-v2/src/engine/studio.js`
- `react-ui-v2/src/engine/types.generated.ts` (new)
- `react-ui-v2/src/engine/types.ts` (new)
- `react-ui-v2/src/screens/Batch.jsx`
- `react-ui-v2/src/screens/FaceManager.jsx`
- `react-ui-v2/src/screens/FacePairs.jsx` (new)
- `react-ui-v2/src/screens/History.jsx`
- `react-ui-v2/src/screens/Live.jsx`
- `react-ui-v2/src/screens/ModelExtras.jsx` (new)
- `react-ui-v2/src/screens/Models.jsx`
- `react-ui-v2/src/screens/OrphanSegments.jsx` (new)
- `react-ui-v2/src/screens/Outputs.jsx`
- `react-ui-v2/src/screens/Projects.jsx`
- `react-ui-v2/src/screens/Settings.jsx`
- `react-ui-v2/src/screens/System.jsx`
- `react-ui-v2/src/screens/Tuning.jsx`
- `react-ui-v2/src/screens/a/HistoryRow.jsx`
- `react-ui-v2/src/screens/a/JobDrawer.jsx`
- `react-ui-v2/src/screens/a/RunTelemetry.jsx` (new)
- `react-ui-v2/src/screens/a/historyModel.js`
- `react-ui-v2/src/screens/b/HardwareCards.jsx`
- `react-ui-v2/src/shell/OfflineBanner.jsx`
- `react-ui-v2/src/shell/shortcuts.js`
- `react-ui-v2/src/studio/AudioLane.jsx`
- `react-ui-v2/src/studio/SceneMarkers.jsx`
- `react-ui-v2/src/studio/Studio.jsx`
- `react-ui-v2/src/studio/Timeline.jsx`
- `react-ui-v2/src/studio/Tools.jsx`
- `react-ui-v2/src/studio/Viewport.jsx`
- `react-ui-v2/src/studio/panels/ATierPanel.jsx`
- `react-ui-v2/src/studio/panels/GradePanel.jsx` (new)
- `react-ui-v2/src/studio/panels/fineTuneSpec.js`
- `react-ui-v2/src/studio/panels/inspectorHelp.js`
- `react-ui-v2/src/studio/panels/uiStore.js`
- `react-ui-v2/src/studio/preview/Diagnostics.jsx`
- `react-ui-v2/src/studio/preview/Loupe.jsx`
- `react-ui-v2/src/studio/preview/Panes.jsx`
- `react-ui-v2/src/studio/preview/Toolbar.jsx`
- `react-ui-v2/src/studio/preview/prefs.js`
- `react-ui-v2/src/studio/preview/sample.js`
- `react-ui-v2/src/styles/app.css`
- `react-ui-v2/src/styles/preview.css`
- `react-ui-v2/src/styles/studio.css`
- `react-ui-v2/vite.config.js`
- `react-ui/mock-server/server.ts`
- `react-ui/src/components/FaceSwap.jsx`
- `react-ui/src/components/Settings.jsx`
- `react-ui/src/components/settingsCatalog.js`
- `docs/PIPELINE_STATE.md`
