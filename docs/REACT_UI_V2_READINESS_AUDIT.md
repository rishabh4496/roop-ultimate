# React UI v2 Readiness Audit (Stage 8A)

**Repository:** `roop-ultimate` (branch `perf/pipeline-optimization`, commit `3612b6e`)  
**Audit scope:** Complete `react-ui-v2/` source & build bundle, shared `@engine` modules in `react-ui/src/`, backend API/WebSocket/checkpoint/queue modules in `app/`, `docs/A_TIER_ARCHITECTURE_SPEC.md`, `docs/PIPELINE_STATE.md`, and `docs/A_TIER_VERIFICATION_REPORT.md`.  
**Constraint respected:** Zero edits made to application source files (`app/`, `react-ui/`, `react-ui-v2/`); this document records all verified findings and concrete Stage 8B remediation diffs.

---

## Executive Summary & Verification Scorecard

| Verification Check | Command (`react-ui-v2/`) | Outcome | Observed Details |
|---|---|---|---|
| Offline bundle & source scan | `npm run verify:offline` | **PASS** (exit 0) | Scanned 161 files (sources + `dist/` bundle); 0 external URLs |
| A-tier generated catalog check | `npm run atier:check` | **PASS** (exit 0) | `controls.generated.json is current.` |
| Production build | `npm run build` | **PASS** with 1 warning | 653 modules -> `dist/` in 433 ms; **chunk warning:** `dist/assets/index-C6kHdqD9.js` is `1,235.82 kB` (`376.83 kB` gzip, > 500 kB single bundle) |
| Static lint (`oxlint`) | `npm run lint` | **PASS** with 4 warnings | 0 errors, **4 warnings** across 165 files in 13 ms (`payload.js:28`, `studio.js:599`, `fineTuneSpec.js:117`, `e2e/features2.spec.js:133`) |
| `SwapPipelineConfig` runtime parity | Static + route audit | **PARTIAL / GAPS** | Spec Pydantic model (`docs/A_TIER_ARCHITECTURE_SPEC.md:170-234`) is doc-only; 5 P0 parity/checkpoint/grading/segment blockers identified |
| Offline font/icon/asset self-containment | `git grep -n -E "https?://"` | **PASS** | Only local Vite proxy `http://127.0.0.1:${apiPort}`, XML SVG NS URIs, and backend `GET /api/update/check` in `System.jsx` |

### Top Stage 8B Blockers (At a Glance)
1. **[P0] Grading Key Mismatch (`lift_m`/`gamma_m`/`gain_m` vs `color_lift`/`color_gamma`/`color_gain`) & Missing Stage 18 LUT/Grading UI:** `app/settings.py:1282-1284` stores `lift_m`/`gamma_m`/`gain_m`, whereas `app/api.py:5085-5087` reads `color_lift`/`color_gamma`/`color_gain`; React UI v2 exposes neither LUT controls nor grading controls.
2. **[P0] `Projects` "Load" Drops Settings & Timeline/Automation:** `Projects.jsx:108,116` tells the user project settings replace current ones, but `app/routes_projects.py:58-186` (`_load_into_runtime`) only restores media and `target_context` — `record["settings"]["payload"]` and `.roop` `timeline`/`automation` are never restored.
3. **[P0] Checkpoint `runtime_identity` Reads Wrong Enhancer Key:** `app/project_checkpoint.py:244` inspects `getattr(cfg, "enhancer", "")` instead of `selected_enhancer` (`app/settings.py:1138`), causing identity drift on headless/config-derived checkpoints.
4. **[P0] Missing "Split into N Segments" Creation Flow in UI v2:** Backend segment custody (`app/roop/segment_output.py`, `app/routes_queue.py:1375-1470`) is repaired, but UI v2 has no UI action to split a clip into N equal segments (unlike V1 `BatchSwap.jsx` / `SegmentBar`); segments only appear via `payload.js:178-188` (`planJobs`) when scene overrides/curves slice a clip.
5. **[P1] History "Apply Settings" Drops Request-Scoped Overrides & Studio Syncs Zero `clipFx` to Server:** `react-ui-v2/src/screens/a/historyModel.js:9-11` (`runSettings`) strips `identity_blend`, `roto_polygons`, `identity_pins`, `override_audio_path`, `enhancer`, and `face_distance`; Studio `clipFx` exists only in `localStorage` (`roop_v2_clipfx`).

---

## 1. 1:1 Backend <-> Frontend Config Parity Matrix

### 1.1 Spec `SwapPipelineConfig` vs Live Runtime `Settings` vs React UI v2

`SwapPipelineConfig` in `docs/A_TIER_ARCHITECTURE_SPEC.md:170-234` is a **design-time Pydantic specification (`BaseModel`, `extra="forbid"`) that does not exist in runtime `app/` Python code**. Live validation/persistence uses `Settings` (`app/settings.py`), `STAGE4_DEFAULTS`/`BOUNDS` (`app/roop/stage4_settings.py`), `requestFields` (`react-ui-v2/src/engine/payload.js`), `FineTune` (`react-ui-v2/src/studio/panels/fineTuneSpec.js`), `ATierPanel` (`react-ui-v2/src/engine/atier/controls.ts`), and `Settings.jsx` (`@schema` generated from `app/settings.py`).

| Domain | Spec / Backend Symbol & Location | Backend Default / Behavior | React UI v2 Control & Store Location | Parity Status & Finding |
|---|---|---|---|---|
| **Pipeline Config Container** | Spec `SwapPipelineConfig` (`docs/A_TIER_ARCHITECTURE_SPEC.md:170-234`) vs `Settings` (`app/settings.py`) + `/api/settings` (`app/api.py:1930-1998`) | Untyped `roop.globals` + `Settings` JSON/YAML + ad-hoc payload coercion | `useStudio.settings` (`react-ui-v2/src/engine/studio.js`) + `payload.js` | **Diverged (Doc-only Pydantic model):** `extra="forbid"` never enforced server-side. |
| **Swap Pairs (`swap_pairs`)** | Spec `swap_pairs: Dict[int, SourceIdentityBank]` (`docs/A_TIER_ARCHITECTURE_SPEC.md:173`) | Live runtime uses `face_mapping` (index array), `target_person_source_mapping` (stable person ID map), `processing_selection` | `react-ui/src/components/faceswap/{faceMapping,processingSelection}.js`; `payload.js:73-125`; `Cast.jsx` | **Schema mismatch (Spec vs Live):** V2 faithfully implements live `face_mapping` + `target_person_source_mapping`, not spec `swap_pairs`. |
| **Keyframe Markers & Overrides** | `.roop` `timeline` (`scene_cuts`, `markers`, `face_segments`) & `automation` (`keyframes`, `fidelity_ramps`, `mask_parameters`) in `app/roop/project_io.py:135-140` | Saved inside `.roop` project JSON (`project_io.py`); runtime swap receives split slice payloads from `planJobs` | `clipFx` (`overrides`, `curves`, `roto`, `pins`, `audio`) stored in `localStorage` key `roop_v2_clipfx` (`studio.js`); `Timeline.jsx`, `CurvesPanel.jsx` | **(a)/(c) Missing server sync:** UI v2 keyframe curves & markers never round-trip with `.roop` files or `/api/settings`. |
| **Detector Hysteresis & Fallbacks** | `max_face_distance` (`0.75`), `track_hold_distance` (`app/settings.py:1305`, `0.95`), `occlusion_grace_frames` (`15`); Spec adds `track_veto_cos_dist`, `fallback_detector_engine`, `allow_closeup_downscale_rescue`, `lm68_probe_interval` | Live implements `max_face_distance`, `track_hold_distance`, `occlusion_grace_frames`; `track_veto_cos_dist` & explicit `fallback_detector_engine` do not exist in `Settings` | `controls.ts` + `ATierPanel.jsx` (`patchFor` enforces `track_hold_distance >= max_face_distance` at `controls.ts:257-264`); `FineTune` | **(a) Unimplemented spec fields:** Spec fields `track_veto_cos_dist`, `fallback_detector_engine`, `allow_closeup_downscale_rescue`, `lm68_probe_interval` absent in both `Settings` and UI v2. |
| **Dense Piecewise Warp & Contour Morph** | `dense_piecewise_warp` (`app/settings.py:1309`, `False`), `swap_contour_morph` (`1310`, `1.0`); Spec `piecewise_profile_yaw_deg` | Live implements both `Settings` keys; `piecewise_profile_yaw_deg` is spec-only | `controls.ts`, `fineTuneSpec.js`, `Settings.jsx` | **Live 1:1 parity** (`piecewise_profile_yaw_deg` unimplemented in backend). |
| **`.dfm` Model Loader** | `app/api.py:1967` (`_dfm_swap_models()` in `/api/meta`); Spec `enable_dfm_loader` (`:184`) | Dynamically discovers `models/dfm/*.dfm` as `dfm:<name>` in `swap_models`; no toggle setting | `ATierPanel.jsx:117-130` (`DfmSelector`), `PipelinePanel.jsx` (`swapperOptions`), `Models.jsx` | **Functional (P2 copy bug):** `ATierPanel.jsx:124` says `"Put DeepFaceLive .dfm files in models/dfm and restart"` even though `/api/meta` scans live without restart. |
| **LivePortrait Expression Restorer** | `app/roop/expression_restorer.py` (14 fields: `expression_restorer`, `expression_pipeline_position`, `expression_eyes/brows/lips/neutral_factor`, `expression_relative_eyes/brows/lips`, `expression_retarget_eyes`, `expression_normalize_eyes`, `expression_eyes_threshold`, `expression_max_open_ratio`, `expression_smooth_keypoints`) | All 14 fields persisted in `Settings` and read by `/api/preview` & `/api/swap` | `fineTuneSpec.js:217-236` exposes **all 14**; `ATierPanel` (`controls.ts:181-196`) exposes **only 5** (missing 9 advanced factors/thresholds) | **Split UI coverage:** Complete in `FineTune` drawer; incomplete in `ATierPanel` quick tab. |
| **Dual Restorer Slots** | `selected_enhancer` (`app/settings.py:1138`), `restorer_2`, `expression_pipeline_position`; Spec adds `dual_restorer_mode`, `dual_restorer_clarity_weight` | Chain runs `restorer 1 -> restorer 2`; refuses identical network twice (`ATierPanel.jsx:199`); `dual_restorer_mode` / `clarity_weight` not in `Settings` | `fineTuneSpec.js:140` (`restorer_2` filters `'Adaptive'`), `controls.ts:190-199` | **Live 1:1 parity** (with `enhancer` vs `selected_enhancer` alias gap in checkpoints, see 1.3). |
| **Per-Region RGB & Grades** | `app/roop/stage4_settings.py:8-9,27-29` (`grade_{skin,eyebrows,lips,hair}_{red,green,blue,exposure,saturation}` = 20 fields) | All 20 bounded in `BOUNDS` and hybrid-gated (`RealityUX` + `compositing_mode != 'legacy'`) | `fineTuneSpec.js:120-124` exposes **all 20** (`gradeChannels`); `controls.ts:202-206` exposes **only 12** (`red, green, blue` — omits `exposure`, `saturation`) | **Incomplete in `ATierPanel`:** Missing 8 exposure/saturation sliders in `controls.ts`. |
| **HiFace Dynamic Detail & HF Texture** | `dynamic_detail_strength` (`stage4_settings.py:23`), `stabilize_hf_texture`, `stabilize_hf_texture_weight`, `hf_flow_backend/vram/weights/cycle_sigma/bilateral_sigma` (`settings.py:1233-1237`) | `dynamic_detail_strength` & `stabilize_hf_*` exposed via `/api/settings`; `hf_flow_*` tuning knobs & spec `hf_wrinkle_preserve_strength` not in `fineTuneSpec`/`ATierPanel` | `fineTuneSpec.js:117` includes `dynamic_detail_strength`; `controls.ts` omits `dynamic_detail_strength` | **Minor gap:** `controls.ts` lacks `dynamic_detail_strength`; `hf_flow_*` absent from Studio & `Settings.jsx`. |
| **Color / Grain / Blur Engines** | `color_transfer_mode` (`/api/meta` `:1976`: `none,rct,lct,mkl,idt`), `stage4_color_mode` (`DFL_MKL,HM_MVGD_CFG,RCT,SOT,LAB_Reinhard,IDT,none`), `stage4_lighting_strength`, `stage4_acuity_strength`, `stage4_grain_strength`, `merger_grain_match`, `merger_motion_blur`; Spec `grain_match_seed` | Spec `color_transfer_mode` (`*_masked`) renamed/split into `color_transfer_mode` + `stage4_color_mode`; `grain_match_seed` unimplemented | `fineTuneSpec.js` & `controls.ts:147-164` (`hybrid` vs `not_hybrid` gates match `procmgr_merger`) | **Good parity** (except Stage 18 LUT/grading below). |
| **Stage 18 3D LUT & Color Grading** | `app/settings.py:1268,1275-1284` (`stereo_mode`, `lut_path`, `lut_bake`, `lut_opacity`, `color_temperature`, `color_tint`, `color_vibrance`, `color_skin_protect`, `lift_m`, `gamma_m`, `gain_m`) | **BUG:** `app/api.py:5085-5087` (`_apply_lut_grading_settings`) reads **`color_lift`, `color_gamma`, `color_gain`**, NOT `Settings`'s `lift_m`/`gamma_m`/`gain_m`! | **ZERO controls in `react-ui-v2/`** (`Studio`, `FineTune`, or `Settings.jsx` LUT grading panel missing) | **(a)+(b) P0 Regression & Key Mismatch:** `lift_m`/`gamma_m`/`gain_m` silently ignored by `/api/preview` & `/api/swap`, and no UI v2 LUT/grading UI exists. |
| **TRT Fallback & Provider Telemetry** | `app/api.py:1811-1893, 1937-1950` (`requested_provider`, `active_provider`, `provider_status`, `degradation_reason`); `app/routes_diagnostics.py:542-545` (`fallbacks.total`, `fallbacks.sites`, `io_fallbacks`) | Live provider probe + per-site fallback counter + video I/O fallback counter | `Models.jsx:45-90` (`CompatPanel`), `ATierPanel.jsx:133-149` (`TrtIndicator`), `HardwareCards.jsx:72-95` (`buildChecks`), `telemetryStore.js:189-200` | **Good parity (P2 detail gap):** `HardwareCards.jsx:94` prints `fallbacks.total` count without showing `tele.fallbacks.sites` breakdown. |
| **GOP Halo Config** | Spec `distributed_overlap_pre_roll_frames`, `distributed_overlap_post_roll_frames` (`docs/A_TIER_ARCHITECTURE_SPEC.md:224-225`) | Hardcoded `halo=12` in `app/roop/distributed_render.py:630` (`plan_chunks(..., n_workers=ram_workers, halo=12)`); **not in `Settings` or `/api/queue/segments*`** | None in `react-ui-v2` | **(a) Missing backend & frontend config:** Hardcoded `12`-frame halo cannot be configured per run or via Settings. |
| **Tile Diffusion & Temporal Smart Skip** | `tile_diffusion_strength`, `tile_diffusion_steps`, `tile_diffusion_tile_size` (`512`), `tile_diffusion_overlap` (`64`) (`app/settings.py:1144-1145`); `temporal_smart_skip` (`60,178,1508`) | All persisted in `Settings` & read by backend | `fineTuneSpec.js:134-135` omits `tile_diffusion_tile_size`/`overlap`; line `186` skips standalone `temporal_smart_skip` (mutated only via `temporalModes.js` presets; visible in `Settings.jsx` `@schema`) | **(a) Incomplete Studio parity:** Users must leave Studio for `Settings.jsx` to tweak `temporal_smart_skip`, and `tile_diffusion_tile_size`/`overlap` have no Studio sliders. |
| **Dead & Intentionally Hidden Keys** | `vfx_multi_pass`, `vfx_export_matte`, `vfx_export_crops` (`settings.py:1269-1271`); 12 unexposed keys (`identity_detail_strength` `:1298`, `temporal_compositing_*` `:1318-1324`, `temporal_quality_*` `:1326-1329`) | Engine does NOT read `vfx_*` (`fineTuneSpec.js:7`); `/api/preview` & `/api/swap` read the 12 unexposed keys | `vfx_*` **STILL rendered in `Settings.jsx`** via `@schema`; the 12 incomplete keys omitted everywhere | **(b) Dead UI controls:** `vfx_*` still in `UI_SETTINGS` / `settings.schema.json` -> `Settings.jsx` renders dead switches. |

---

### 1.2 Flagged `(a)` Missing, `(b)` Dead/Unmapped/Mismatched Keys, and `(c)` Checkpoint / History Migration Gaps

#### `(a)` Backend Features Missing from React UI v2
1. **Stage 18 3D LUT & Color Grading (`lut_path`, `lut_bake`, `lut_opacity`, `color_temperature`, `color_tint`, `color_vibrance`, `color_skin_protect`, `color_lift`/`gamma`/`gain`, `stereo_mode`):** Backend routes apply these in `app/api.py:5075-5089`, and `Settings` persists them (`app/settings.py:1268,1275-1284`), yet UI v2 omits LUT selection, grading wheels/sliders, and stereo selector.
2. **GOP Halo Config (`halo`):** `app/roop/distributed_render.py:630` hardcodes `halo=12` rather than reading `Settings` (`distributed_overlap_pre_roll_frames` / `post_roll_frames` or `distributed_overlap_halo_frames`).
3. **Standalone `temporal_smart_skip` toggle & `tile_diffusion_tile_size` / `tile_diffusion_overlap` in Studio:** Excluded from `fineTuneSpec.js:134-135,186` (`temporal_smart_skip` is only toggled by presets in `temporalModes.js`).
4. **In `ATierPanel` (`react-ui-v2/src/engine/atier/controls.ts`):** Missing 7 of 10 `preserve_*` BiSeNet toggles (`preserve_skin`, `eyebrows`, `eyes`, `nose`, `upper_lip`, `lower_lip`, `neck`), 8 of 20 `grade_*` channels (`exposure`, `saturation`), 9 of 14 `expression_*` sliders/flags, and `dynamic_detail_strength` (all exist in `fineTuneSpec.js`).
5. **Client-only `clipFx` (`roto`, `pins`, `overrides`, `curves`, `audio`) never persisted to `.roop` project files (`app/roop/project_io.py:135-140`).**

#### `(b)` Dead, Unmapped, or Mismatched Keys
1. **CRITICAL — `lift_m`/`gamma_m`/`gain_m` vs `color_lift`/`color_gamma`/`color_gain`:**
   - `app/settings.py:1282-1284` & `save()` (`1730-1732`) define `self.lift_m`, `self.gamma_m`, `self.gain_m`.
   - `app/api.py:5085-5087` (`_apply_lut_grading_settings`) reads `payload.get("color_lift", getattr(CFG, "color_lift", 0.0))` (and `color_gamma`, `color_gain`). Unless a client sends `color_*` explicitly, `CFG.lift_m`/`gamma_m`/`gain_m` are ignored!
2. **Dead VFX Switches Exposed in `Settings.jsx`:** `vfx_multi_pass`, `vfx_export_matte`, `vfx_export_crops` (`app/settings.py:110-112,1269-1271`) remain in `UI_SETTINGS` / `settings.schema.json` -> rendered in `Settings.jsx`, despite `fineTuneSpec.js:7` noting *"nothing in the engine reads them"*.
3. **Alias Divergence (`enhancer` vs `selected_enhancer`, `face_distance` vs `max_face_distance`, `upscale` vs `subsample_upscale`, `autorotate` vs `autorotate_faces`, `clip_text` vs `mask_clip_text`):** `payload.js:112-119` translates UI keys to backend aliases for `/api/swap`, while `Settings.jsx` & `historyModel.js` filter strictly against `schema.settings`, breaking round-trip reload (below).

#### `(c)` History & Project Checkpoint Migration Gaps (Crash / Silent Data Loss Risks)
1. **CRITICAL (`app/routes_projects.py:58-186` + `react-ui-v2/src/screens/Projects.jsx:108,116`):** `_load_into_runtime(record)` restores `sources`, `target`, `target_faces`, and `target_context` (`face_mapping`, `person_names`), then `Projects.jsx:117` calls `useStudio.getState().boot()`. **`_load_into_runtime` never applies `record["settings"]["payload"]` to `roop_globals.CFG`**, and UI v2 never hydrates `.roop` `timeline`/`automation` into `clipFx`. Clicking **Load** after confirming *"Its media, sources and settings replace the current ones"* silently leaves the old settings in place.
2. **CRITICAL (`app/project_checkpoint.py:244`):** `runtime_identity()` inspects `"enhancer"` on `cfg`:
   `key: payload.get(key, getattr(cfg, key, "")) for key in ("swap_model", "enhancer", ...)`
   `Settings` uses `selected_enhancer` (`app/settings.py:1138`), NOT `enhancer`, so headless `.roop` renders (`project_render.py:51,71`) or validation passes comparing against `CFG` compare `""` against saved `"UltraMax"` and report false model mismatch or record an empty enhancer.
3. **CRITICAL (`app/routes_projects.py:236-238` + `app/project_checkpoint.py:831-843`):** `project_load()` calls `_validated(record)` (`quick=True`) before loading. Old or headless `.roop` checkpoints with empty `output: {}`, stale `template`, or different provider/device flags fail `validate()` and throw HTTP 409 **even for Read/Load into Studio** (unlike Resume, Load only inspects the scene/media and should tolerate recoverable setting/provider/output diffs or offer an explicit `?force=true` migration path).
4. **HIGH (`react-ui-v2/src/screens/a/historyModel.js:9-11`):** `runSettings(settings)` drops every key not in `schema.settings`, so **History -> Apply settings** silently discards `identity_blend`, `roto_polygons`, `identity_pins`, `mouth_custody_mode`, `override_audio_path`, and `frame_start`/`frame_end` (if stored in snapshot), and drops `enhancer`/`face_distance` if the history row pre-dated `selected_enhancer`/`max_face_distance` normalization.

---

### 1.3 Concrete Stage 8B Diffs — Backend Parity & Checkpoints

```diff
--- a/app/api.py
+++ b/app/api.py
@@ -5082,9 +5082,12 @@ def _apply_lut_grading_settings(payload):
         roop_globals.color_tint = float(payload.get("color_tint", getattr(roop_globals.CFG, "color_tint", 0.0)))
         roop_globals.color_vibrance = float(payload.get("color_vibrance", getattr(roop_globals.CFG, "color_vibrance", 0.0)))
         roop_globals.color_skin_protect = float(payload.get("color_skin_protect", getattr(roop_globals.CFG, "color_skin_protect", 1.0)))
-        roop_globals.color_lift = float(payload.get("color_lift", getattr(roop_globals.CFG, "color_lift", 0.0)))
-        roop_globals.color_gamma = float(payload.get("color_gamma", getattr(roop_globals.CFG, "color_gamma", 1.0)))
-        roop_globals.color_gain = float(payload.get("color_gain", getattr(roop_globals.CFG, "color_gain", 1.0)))
+        roop_globals.color_lift = float(payload.get(
+            "color_lift", payload.get("lift_m", getattr(roop_globals.CFG, "color_lift", getattr(roop_globals.CFG, "lift_m", 0.0)))))
+        roop_globals.color_gamma = float(payload.get(
+            "color_gamma", payload.get("gamma_m", getattr(roop_globals.CFG, "color_gamma", getattr(roop_globals.CFG, "gamma_m", 1.0)))))
+        roop_globals.color_gain = float(payload.get(
+            "color_gain", payload.get("gain_m", getattr(roop_globals.CFG, "color_gain", getattr(roop_globals.CFG, "gain_m", 1.0)))))
     except (TypeError, ValueError):
         pass
```

```diff
--- a/app/project_checkpoint.py
+++ b/app/project_checkpoint.py
@@ -239,11 +239,14 @@ def runtime_identity(payload: Mapping[str, Any], cfg: Any, effective_provider: A
     return {
         "provider": provider,
         "precision": str(payload.get("trt_precision") or getattr(cfg, "trt_precision", "")),
         "models": {
-            key: payload.get(key, getattr(cfg, key, ""))
-            for key in ("swap_model", "enhancer", "mask_engine", "mask_engine_2",
-                        "detector_engine", "upscale_model_after", "interp_after_swap",
-                        "recognizer")
+            key: (
+                payload.get("enhancer", payload.get("selected_enhancer", getattr(cfg, "selected_enhancer", getattr(cfg, "enhancer", ""))))
+                if key == "enhancer"
+                else payload.get(key, getattr(cfg, key, ""))
+            )
+            for key in ("swap_model", "enhancer", "restorer_2", "mask_engine", "mask_engine_2",
+                        "detector_engine", "upscale_model_after", "interp_after_swap",
+                        "recognizer")
         },
```

```diff
--- a/app/routes_projects.py
+++ b/app/routes_projects.py
@@ -181,6 +181,13 @@ def _load_into_runtime(record):
     api.state.active_target_source_mapping = (
         dict(saved_mapping) if isinstance(saved_mapping, dict)
         else list(saved_mapping or []) if isinstance(saved_mapping, list) else {})
+    saved_payload = dict((record.get("settings") or {}).get("payload") or {})
+    if saved_payload:
+        cfg = api.roop_globals.CFG
+        for key, value in saved_payload.items():
+            target_key = "selected_enhancer" if key == "enhancer" and hasattr(cfg, "selected_enhancer") else key
+            if hasattr(cfg, target_key):
+                setattr(cfg, target_key, value)
+        cfg.save()
     api._save_active_target_context_locked()
     return api.get_state()
```

```diff
--- a/react-ui-v2/src/screens/a/historyModel.js
+++ b/react-ui-v2/src/screens/a/historyModel.js
@@ -6,8 +6,14 @@
 import schema from '@schema';
 
+const REQUEST_SCOPED_KEYS = new Set([
+  'roto_polygons', 'identity_pins', 'identity_blend',
+  'mouth_custody_mode', 'override_audio_path',
+]);
+
 /** History snapshots also contain request-specific media, selections and tool state. */
 export function runSettings(settings) {
-  return Object.fromEntries(Object.entries(settings || {}).filter(([key]) => Object.hasOwn(schema.settings, key)));
+  const src = settings || {};
+  const out = {};
+  for (const [k, v] of Object.entries(src)) {
+    if (k === 'enhancer' && src.selected_enhancer === undefined) out.selected_enhancer = v;
+    else if (k === 'face_distance' && src.max_face_distance === undefined) out.max_face_distance = v;
+    else if (Object.hasOwn(schema.settings, k) || REQUEST_SCOPED_KEYS.has(k)) out[k] = v;
+  }
+  return out;
 }
```

*(Also remove `vfx_multi_pass`, `vfx_export_matte`, `vfx_export_crops` from `UI_SETTINGS` in `app/settings.py` lines `110-112` and regenerate `app/settings.schema.json` + `react-ui-v2/src/components/settingsCatalog.js` via `python tools/gen_settings.py`.)*

---

## 2. All 10 Screens Functional Check

### 2.1 Hash Routing & Screen Inventory

Hash router in `react-ui-v2/src/App.jsx:48-64, 127-149` resolves `#/<route>` cleanly and falls back unrecognized hashes to `'studio'`. All 10 screens render in production build with functional backend API wiring:

| # | Route | Screen Component | Key Capabilities Verified | Findings / Gaps |
|---|---|---|---|---|
| 1 | `#/studio` | `screens/Studio.jsx` | Viewport (`Swap`/`Original`/`Compare`/`Quad`/`Ref`/`Grid`/`Sweep`), `Cast`, `Inspector` (`PipelinePanel`, `FineTune`, `ATierPanel`, `MasksPanel`, `AudioPanel`, `IdentityPanel`), `Timeline`, `RunDeck`, `ScrubBar` | No live audio playback/scrubbing in Viewport (`AudioLane.jsx` shows waveform only); `clipFx` lives only in `localStorage`; `Sweep` (`sweep.js:20`) cannot vary `face_mask_blend`; `ATierPanel.jsx:124` has stale "and restart" note for `.dfm`. |
| 2 | `#/batch` | `screens/Batch.jsx` | Multi-target queue matrix, job inspect drawer, `Segments` section (`Batch.jsx:264`), batch export/start/pause/cancel | **P0 Segment Bug:** No "Split into N equal segments" button/action (unlike V1 `BatchSwap.jsx` / `batchMatrix.js:stageSegments`); `Segments` only appears if Timeline overrides/curves slice a clip into >=2 pieces (`payload.js:178-188`). |
| 3 | `#/library` | `screens/Library.jsx` | Target & source media browser, metadata/dimensions, multi-file upload, assign to Studio cast/target | Uploads lack `AbortController` signal on fast screen navigation (minor noise/bandwidth). |
| 4 | `#/faces` | `screens/FaceManager.jsx` | Persistent FaceSet gallery (`FaceSet V2`), per-person source gallery, embedding quality hints, export/import | Same missing `AbortController` on long multi-file imports (`FaceManager.jsx:108,115,123`). |
| 5 | `#/models` | `screens/Models.jsx` | Swappers, restorers, `.dfm` models, TRT engine pre-compile, compatibility checker (`CompatPanel`), VRAM/weights inspection | Working cleanly; shares backend `/api/meta` and `/api/update/check`. |
| 6 | `#/editor` | `screens/Editor.jsx` | Post-render clip compare (`WipeCompare.jsx`), trim/extract/export tools, audio playback in `WipeCompare` | Functional; uploads have no unmount `AbortController` (`Editor.jsx:95,123,147,189,200`). |
| 7 | `#/outputs` | `screens/Outputs.jsx` | Rendered outputs grid, `Lightbox.jsx` (`VideoStage` with audio + playback speed + A/B compare), delete/open folder | Does not surface `.segments/<group>/` status or joined-slice actions directly (only visible in `Batch` sidebar when >=2 queue slices exist, and `.segments/` excluded from `/outputs` by `routes_output.py:55`). |
| 8 | `#/history` | `screens/History.jsx` | Filterable/sortable past run ledger, telemetry status badge (`verified`/`problems`/`unverified`), `CompareDrawer`, `HistoryRow` Apply settings | **P1:** `Apply settings` strips request-scoped keys via `historyModel.js:9-11` (`runSettings`). |
| 9 | `#/settings` | `screens/Settings.jsx` | Tabbed config (`Engine`, `Outputs`, `Projects`, `Storage`, `Tuning`, `System`), live schema search (`#q=`), auto-save/reset/defaults | **P0** in embedded `Projects` sub-tab (`routes_projects.py:185` drops settings on Load); **P2** at `Settings.jsx:405`: `?tab=tuning&q=blend` forces `tab` back to `'engine'` because `!q && ...` overrides `requested`; `Settings.jsx:184` module-level `autoSaveTimer` & `212` uncancelled `1900ms` flash timeout. |
| 10 | `#/live` | `screens/Live.jsx` | Webcam / RTSP live feed start/stop, device & resolution selector, live swapped frame stream (`LiveFrame.jsx`, `useLive.js`), diagnostics | Timer/interval cleanups verified in `LiveFrame.jsx:14-38` and `useLive.js:74-91`. |

### 2.2 Render Monitors, Scopes & Audio Audit
- **Render Monitors (`RunMonitor.jsx` inside `RunDeck.jsx:215`):** Live frame stream, smoothed head-pose yaw/pitch/roll HUD (`headPoseModel.js`), per-frame stage latency breakdown, and `ROOP_PROFILE` counters.
- **Scopes (`Scopes.jsx` + `scopeMath.js`) & Diagnostics (`Diagnostics.jsx`):** RGB Parade, Luma Waveform, and Cb/Cr Vectorscope (with 123° skin-tone line) computed directly from rendered Viewport frames via Canvas `2D`; Diagnostics renders Final / Wipe / Color-coded Mask overlay (swap green, XSeg red, BiSeNet blue, brush magenta) and Tracker HUD.
- **Audio Preview Gap in Studio:** `AudioLane.jsx:1-60` polls `/api/target/waveform` and `/api/audio/waveform` with proper `alive` + `clearTimeout` cleanup (`lines 21-45`) and draws waveforms with slip offset visualization. However, **Studio `Viewport.jsx` renders JPEG frame snapshots with zero `<audio>`/`<video>` playback**, so users adjusting `audio_offset_ms` or dubbed tracks cannot audition audio sync inside Studio (audio playback only exists post-render in `Outputs` `Lightbox.jsx` and `Editor` `WipeCompare.jsx`).

### 2.3 Batch / Outputs Segment-Processing Bug Audit

**What IS already fixed (backend verified):**
- `app/roop/segment_output.py:14` isolates slices into `{output_dir}/.segments/<group>/seg_{index:04d}_{start}_{end}.{ext}` so distinct slices get unique filenames and survive `clear_output` (`app/roop/core.py:2095-2105`).
- `app/routes_output.py:55` ignores dotfiles/directories (`.segments`), preventing unfinished raw slices from cluttering the main `Outputs` gallery, while `_join_group` (`app/routes_queue.py:1458-1470`) losslessly concatenates complete groups into `{stem}_joined.{ext}` (appearing in `Outputs`).
- `app/routes_queue.py:1375-1455` (`_segment_groups_snapshot`, `/api/queue/segments`, `/api/queue/segments/rerender`) accurately tracks per-slice existence/byte sizes, blocks premature joins with `join_blocked`, and clears `group_join` when a slice is re-rendered.

**What IS still broken / missing in React UI v2:**
1. **No "Split into N equal segments" action in `Batch.jsx` or `RunDeck.jsx`:** V1 provided `stageSegments` (`BatchSwap.jsx` / `batchMatrix.js`) and `SegmentBar` to split a long target video into N equal parallel/resumable segment jobs carrying `{ segment: { group, index, count } }`. In V2, `Segments.jsx` (rendered only at `Batch.jsx:264`) returns `null` unless `payload.js:178-188` (`planJobs`) happens to slice a clip due to Timeline scene overrides or curves (`plan.pieces.length > 1`). There is zero user control to split a clip into N segments for Batch fault tolerance or joining.
2. **Orphan `.segments/` visibility:** If a multi-segment queue is aborted or removed from the queue, completed slices in `.segments/<group>/` remain invisible in `Outputs.jsx` until inspected via `Settings -> Storage`.

#### Concrete Stage 8B Diff — Add Equal N-Way Segment Split Helper in `@engine` & `Batch.jsx`

```diff
--- a/react-ui-v2/src/engine/payload.js
+++ b/react-ui-v2/src/engine/payload.js
@@ -186,3 +186,25 @@ export function planJobs(s, plan) {
     ...(plan.pieces.length > 1 ? { segment: { group, index: i + 1, count: plan.pieces.length } } : {}),
   }));
 }
+
+/** Split the active In/Out range into `count` equal contiguous segment queue jobs sharing one group ID. */
+export function splitSegmentJobs(s, count) {
+  const n = Math.max(2, Math.min(32, Math.round(Number(count) || 2)));
+  const t = s.targets?.[s.selectedTarget ?? 0];
+  if (!t) return [];
+  const { a: lo, b: hi } = inOutOf(t);
+  const total = hi - lo + 1;
+  const actual = Math.min(n, total);
+  const group = `seg-${Date.now().toString(36)}`;
+  const name = t.name || 'clip';
+  const jobs = [];
+  for (let i = 0; i < actual; i++) {
+    const start = lo + Math.floor((i * total) / actual);
+    const end = i === actual - 1 ? hi : lo + Math.floor(((i + 1) * total) / actual) - 1;
+    jobs.push(buildQueueJob(s, {
+      label: `${name} · seg ${i + 1}/${actual} (${start}-${end})`,
+      frame_start: start, frame_end: end,
+      segment: { group, index: i + 1, count: actual },
+    }));
+  }
+  return jobs;
+}
```

*(Wire a `Split into N segments` control in `Batch.jsx` toolbar/add-target flow that calls `splitSegmentJobs(useStudio.getState(), n)` -> `addToQueue(jobs)` so `Segments.jsx` immediately tracks, re-renders, and joins the split outputs.)*

### 2.4 `test_ui2_integration` & `react-ui-v1` Tag Investigation

- **Current repo state (verified):**
  - `app/tests/test_ui2_integration.py` **does not exist** (superseded by `app/tests/test_backend_serves_ui_v2.py`, which tests `/v2/` serving, offline bundled `.woff2` assets, path traversal protection, and `/api/ui/status`).
  - `react-ui-v1-backup/` **does not exist** on disk or in tracked git paths.
  - Git tag `react-ui-v1` **does exist** in the repository.
- **Root cause of confusion:** Five documentation files (`docs/development/KNOWN_ISSUES.md:512-520`, `CURRENT_STATE.md`, `VALIDATION_MATRIX.md`, `UI2_FINAL_ACCEPTANCE.md`, `SESSION_HANDOFF.md`) still instruct operators/CI to invoke `test_ui2_integration.py` / `test_ui2_*.py` referencing the removed `react-ui-v1-backup` check.

#### Concrete Stage 8B Diff — Stale `test_ui2_integration` Documentation Cleanup

```diff
--- a/docs/development/KNOWN_ISSUES.md
+++ b/docs/development/KNOWN_ISSUES.md
@@ -509,15 +509,11 @@
 
 50. **RESOLVED - the V1-preservation guard could not run on a second machine.**
-    `test_ui2_integration.test_v1_remains_available_and_is_not_imported_by_v2`
-    asserted on `react-ui-v1-backup/src/App.jsx`, which `.gitignore` excludes.
-    It passed only on the machine that happened to create that directory, and
-    FAILED on this host and on any fresh user clone - a V1-preservation guard
-    that cannot run on a second machine cannot protect V1 anywhere. It now
-    asserts tracked V1 (filesystem plus `git ls-files`) and that V1 stays
-    launchable. The `react-ui-v1` tag that `.gitignore` names as the canonical
-    backup did not exist; it has been created, and a new test asserts it
-    resolves and contains V1. This closes the Stage 17A rollback-provenance gap.
+    Superseded: `test_ui2_integration.py` and the untracked `react-ui-v1-backup/`
+    check were retired in favor of `app/tests/test_backend_serves_ui_v2.py`
+    (serving, offline `.woff2` bundling, and `/api/ui/status`), tracked `react-ui/`,
+    and the canonical `react-ui-v1` git tag. UI v2 offline & static checks run via
+    `react-ui-v2` scripts `npm run verify:offline`, `npm run lint`, and `npm run build`.
```

*(Apply matching updates to `docs/development/CURRENT_STATE.md`, `VALIDATION_MATRIX.md`, `UI2_FINAL_ACCEPTANCE.md`, and `SESSION_HANDOFF.md`.)*

---

## 3. Zero-Regression & Offline Compliance Scan

### 3.1 External URL / CDN / Font / Icon Scan
- **Automated gate:** `cd react-ui-v2; npm run verify:offline` -> **PASS** (161 files across source & `dist/` scanned; 0 external URLs).
- **Direct regex scan (`git grep -n -E "https?://"` on `src/`, `index.html`, `vite.config.js`, `public/`):**
  - `vite.config.js:16,18`: `http://127.0.0.1:${apiPort}` (local Vite dev proxy only).
  - `public/favicon.svg:1`, `public/icons.svg:1`, `src/styles/app.css:72`: XML namespace string `http://www.w3.org/2000/svg` inside SVGs / inline `data:` URI.
  - Fonts: 100% locally bundled `@fontsource-variable/geist` & `@fontsource-variable/jetbrains-mono` `.woff2` files emitted into `dist/assets/`.
  - Icons: 100% locally bundled `lucide-react` components + `public/icons.svg`.
  - **Only permitted external call:** Clicking **"Check compatibility"** in `Settings -> System` (`System.jsx:175-188`) calls local `GET /api/update/check` -> server-side outbound request in `app/routes_diagnostics.py:586`. Zero client-side outbound calls exist anywhere in `react-ui-v2`.

### 3.2 WebSockets, Timers, Memory Leaks & Console Hygiene
- **`useTelemetrySocket.js` (`react-ui/src/useTelemetrySocket.js:31-42, 73-149`):** Exponential backoff (`500 ms .. 15 s` + jitter), pauses retries while `document.hidden`, wakes cleanly on `visibilitychange`/`focus`/`online`, closes deterministically on unmount (`closedByUsRef.current = true`), and enforces a 45 s silence watchdog. No reconnect storm risk observed.
- **Intervals & `requestAnimationFrame` Loops:** Verified `clearInterval` / `clearTimeout` / `cancelAnimationFrame` pairs on unmount in `Scopes.jsx:127-135`, `Loupe.jsx:18-69`, `GridView.jsx:127-134`, `SweepView.jsx:78-82`, `LiveFrame.jsx:14-38`, `useLive.js:74-91`, `telemetry.js:53-67`, `VideoStage` (`Lightbox.jsx:180-252`), and `Projects.jsx:97-101`.
- **Minor cleanup / hygiene issues found:**
  1. `Settings.jsx:212-218`: nested `setTimeout(() => row.classList.remove('sb-flash'), 1900)` inside a `120 ms` timeout is not tracked for cleanup if `Settings` unmounts mid-flash.
  2. `Settings.jsx:184`: module-level `let autoSaveTimer` persists across unmount if auto-save is active.
  3. `Editor.jsx:95,123,147,189,200`, `FaceManager.jsx:108,115,123`, `Library.jsx`: upload requests via `postFile` / `postFiles` lack an `AbortController` `{ signal }` tied to component unmount.

### 3.3 Lint & Vite Build Warnings (Concrete Stage 8B Diffs)
1. **`oxlint` (`npm run lint`):** 4 warnings, 0 errors across 165 files:
   - `src/engine/payload.js:28` (`no-useless-fallback-in-spread`)
   - `src/engine/studio.js:599` (`no-useless-fallback-in-spread`)
   - `src/studio/panels/fineTuneSpec.js:117` (`no-useless-spread`)
   - `e2e/features2.spec.js:133` (`no-useless-escape`)
2. **`vite build` (`npm run build`):** `dist/assets/index-C6kHdqD9.js` is `1,235.82 kB` (> 500 kB Vite chunk warning) because all 10 screens and `recharts` / `lucide-react` / React ship in one eager chunk in `App.jsx` & `vite.config.js`.

```diff
--- a/react-ui-v2/src/studio/panels/fineTuneSpec.js
+++ b/react-ui-v2/src/studio/panels/fineTuneSpec.js
@@ -113,10 +113,9 @@
     id: 'restoration',
     title: 'Restoration & colour',
     items: [
-      { group: 'Color & camera match', items: [
-        ...['stage4_lighting_strength', 'dynamic_detail_strength', 'stage4_acuity_strength', 'stage4_grain_strength']
-          .map((key) => ({ key, when: hybrid })),
-      ] },
+      { group: 'Color & camera match', items: ['stage4_lighting_strength', 'dynamic_detail_strength', 'stage4_acuity_strength', 'stage4_grain_strength']
+        .map((key) => ({ key, when: hybrid })) },
```
*(Similarly remove `|| {}` inside object spreads at `payload.js:28` and `studio.js:599`, and replace `\/` with `/` in `e2e/features2.spec.js:133`.)*

```diff
--- a/react-ui-v2/vite.config.js
+++ b/react-ui-v2/vite.config.js
@@ -44,5 +44,17 @@ export default defineConfig({
     proxy,
     fs: { allow: [here, ENGINE, resolve(here, '../app/settings.schema.json')] },
   },
   preview: { port, proxy },
+  build: {
+    rolldownOptions: {
+      output: {
+        codeSplitting: {
+          groups: [
+            { name: 'vendor', test: /node_modules[\\/](react|react-dom|zustand|lucide-react)/ },
+            { name: 'charts', test: /node_modules[\\/]recharts/ },
+          ],
+        },
+      },
+    },
+  },
 })
```

---

## 4. Prioritized Stage 8B Execution Checklist

### P0 — Blockers (Must Fix Before UI v2 Cutover)
- [ ] **Fix color grading key mismatch & unify aliases:** Update `app/api.py:5085-5087` (`_apply_lut_grading_settings`) so `color_lift`/`color_gamma`/`color_gain` fall back to `Settings`'s `lift_m`/`gamma_m`/`gain_m`.
- [ ] **Fix `Projects -> Load` discarding settings:** Update `app/routes_projects.py:185` (`_load_into_runtime`) to apply `record["settings"]["payload"]` (translating `enhancer` -> `selected_enhancer`) onto `CFG` and save; stop blocking Read-only `Load` (`routes_projects.py:236-238`) with hard 409 on non-fatal output/provider diffs.
- [ ] **Fix `runtime_identity` enhancer key bug:** Update `app/project_checkpoint.py:244` to check `selected_enhancer` alongside `enhancer` (and include `restorer_2`).
- [ ] **Restore "Split into N equal segments" workflow in `Batch.jsx`:** Add `splitSegmentJobs(state, count)` in `react-ui-v2/src/engine/payload.js` and expose a split control in `Batch.jsx` so users can create fault-tolerant joinable multi-segment runs without relying on accidental Timeline overrides.

### P1 — Missing Features & Sync Gaps
- [ ] **Expose Stage 18 3D LUT & Color Grading controls (`lut_path`, `lut_bake`, `lut_opacity`, `color_temperature`, `color_tint`, `color_vibrance`, `color_skin_protect`, `color_lift/gamma/gain`, `stereo_mode`)** in UI v2 `Studio` / `FineTune` / `Settings` (or confirm intentional deprecation if omitted from Studio).
- [ ] **Fix `History -> Apply settings` key loss:** Update `react-ui-v2/src/screens/a/historyModel.js:9-11` (`runSettings`) to preserve `roto_polygons`, `identity_pins`, `identity_blend`, `mouth_custody_mode`, `override_audio_path`, and `enhancer` / `face_distance` legacy aliases.
- [ ] **Expose GOP `halo` (`distributed_overlap_*_frames`)** from `Settings` instead of hardcoding `halo=12` in `app/roop/distributed_render.py:630`, and surface it in `Settings -> Tuning`.
- [ ] **Sync `clipFx` (`overrides`, `curves`, `roto`, `pins`, `audio`) into `.roop` project `timeline`/`automation` (`project_io.py:135-140`)** so projects saved in `localStorage` survive machine/browser swaps.
- [ ] **Harmonize `ATierPanel` (`controls.ts`) vs `FineTune` (`fineTuneSpec.js`):** Add `dynamic_detail_strength`, remaining 7 BiSeNet `preserve_*` switches, 8 `grade_*_{exposure,saturation}` channels, and `tile_diffusion_{tile_size,overlap}` + standalone `temporal_smart_skip` toggle in Studio; drop dead `vfx_*` keys from `app/settings.py` `UI_SETTINGS` & regenerate `settings.schema.json`.
- [ ] **Add Studio audio auditioning (scrubbing / snippet playback)** alongside `AudioLane.jsx` so `audio_offset_ms` and replacement audio sync can be checked pre-render.
- [ ] **Clean stale `test_ui2_integration.py` / `react-ui-v1-backup` documentation** across `KNOWN_ISSUES.md` and sibling `docs/development/*.md` docs to point at `app/tests/test_backend_serves_ui_v2.py` and `react-ui-v2` npm scripts.

### P2 — UX Polish, Hygiene & Build Optimization
- [ ] **Fix `Settings.jsx:405` hash tab+query conflict** (`!q && TABS.some(...)` currently resets `?tab=` whenever `&q=` is also passed).
- [ ] **Remove `.dfm` "and restart" stale copy** in `react-ui-v2/src/studio/panels/ATierPanel.jsx:124`.
- [ ] **Display per-site fallback breakdown (`tele.fallbacks.sites`)** in `react-ui-v2/src/screens/b/HardwareCards.jsx:93-94`.
- [ ] **Split Vite chunk (`vite.config.js` `build.rolldownOptions.output.codeSplitting` or lazy screen imports in `App.jsx`)** to eliminate the `1,235.82 kB` (>500 kB) bundle warning.
- [ ] **Resolve the 4 `oxlint` warnings** (`payload.js:28`, `studio.js:599`, `fineTuneSpec.js:117`, `e2e/features2.spec.js:133`) and add `clearTimeout` / `AbortController` guards in `Settings.jsx:212`, `Editor.jsx`, `FaceManager.jsx`, and `Library.jsx`.
- [ ] **Surface `.segments/` orphan cleanup / quick link** inside `Outputs.jsx` when `.segments` groups exist on disk.
