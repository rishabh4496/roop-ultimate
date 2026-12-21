# Roop Ultimate 2027 upgrade contract

**Contract revision:** 3 (P0A baseline, P0B cleanup safety and P0C quality/evidence work)  
**Playbook:** `roop_ultimate_2027_master_upgrade_playbook_v5.md`, SHA-256 `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`  
**Baseline:** `0a1581153bab653d8c7257df8d6b3fd2736d8c83`  
**P0A disposition:** **Current status BLOCKED; do not advance.** The earlier `PASS_WITH_LIMITS` wording is historical only. The current receipt is `BLOCKED`, its required independent-review check is a stale historical `FAIL`, and the latest validator reports 12 P0A errors. A separate current read-only review also returned `BLOCKED`, but no hash-bound review artifact has been added. Correct the final-gate wording, obtain a current hash-bound independent review, reconcile the receipt chain, and require validator acceptance before P0B. `SAFE_DELETE` remains empty and uncertain paths stay protected. No application source was changed during P0A.

**P0B disposition:** **Current receipt FAIL; not accepted.** The latest validator reports 16 P0B errors, including stale receipt/dependency and shared-contract hashes, malformed blocker, owner, L2, and reviewer evidence. Earlier provisional `PASS_WITH_LIMITS` wording is historical only. No tracked source files were deleted and uncertain paths remain protected. Runtime, benchmark, launcher and V2 build evidence remain `UNVERIFIED`.
**P0C disposition:** **Current package not accepted.** The receipt says `PASS_WITH_LIMITS` and an earlier review record reported that decision, but the latest validator reports 39 errors; command evidence conflicts, required canonical acceptance records are missing, and the current receipt chain is invalid. Do not advance to P0D.
**P0D disposition:** **Current package not accepted.** Its receipt says `PASS_WITH_LIMITS`, while its report says `NOT REVALIDATED`, the independent review is `FAIL`, and the latest validator reports 43 errors. Required command/check bindings and hashes must be reconciled after P0A–P0C.

## 1. Verified repository and module map

### Tracked inventory

At the baseline SHA, the recursive tree contains **2,612 tracked blobs + 147 tree objects = 2,759 Git entries**. There are no submodules or tracked symlinks; seven tracked Git LFS entries are image/UI assets, and no model weights are tracked under `app/models/`. No LFS payload was fetched. Reproducible copies of the baseline path snapshot, path list, owner map, LFS-pointer inventory, V5 stage heading index and per-stage digest map are included under `docs/audits/2027-v5/evidence/`; hashes:

| Inventory | SHA-256 | Coverage / limit |
|---|---|---|
| `baseline-tree.tsv` | `b191b23ad50887f84b287822b806f0d736a2853eb542828ed4ec3652eb6dc974` | `git ls-tree -r -t --long` inventory at the pinned baseline: 2,612 blobs plus 147 tree objects = 2,759 entries |
| `tracked-paths.zlist` | `dd02ebb04754718551018bab8ac1758f99efca93fdd6aafbceb3e4915e8825ba` | 2,612 tracked paths |
| `audit-ownership.tsv` | `2ece3452e86d12babe12643716c6604e56fc6610df950e55b877d6dd6200f53b` | One logical audit owner for every tracked path; dynamic references are explicitly `UNVERIFIED`, not absent |
| `baseline-lfs.txt` | `bcf68d91ee382c2d8c75df53b23ca87995ebfc494837749300a0e880bfbb7b4c` | Seven LFS pointers; no payload fetched |
| `v5-stage-heading-index.txt` | `894b1e37ac8af633b6d5144ef03f383477b181633c71124636d198dafdd20f41` | 42 headings extracted from the user-supplied V5 playbook |
| `v5-stage-section-digests.tsv` | `abbaecb074bbbe4c5c698015cd514b33f79032638d46ebe336804e766de5e7a3` | Per-stage section digests; do not treat digests alone as having read the full source text |

The local inventory is evidence, not deletion permission. The owner map is a directory-based first pass; it is not a complete per-file import/dynamic-reference graph. No candidate is classified `SAFE_DELETE` until the relevant runtime, build, packaging, test, documentation, dynamic-import and user-facing references are independently checked.

### Top-level directory and module map

| Tracked path | Verified role and live interface |
|---|---|
| Root policy, manifests and launchers (`AGENTS.md`, `CLAUDE.md`, `PRECISION_POLICY.md`, `CUDA_EXECUTION_POLICY.md`, `OPTIMIZATION_PLAN.md`, `PERFORMANCE_BASELINE.md`, `*.js`, `run.py`, root npm files) | Governance, Pinokio entrypoints, Python shim and package metadata. `CLAUDE.md` delegates to `AGENTS.md`, then precision and CUDA policies. `start.js` delegates to `start_react.js`; `pinokio.js` keeps a separate legacy option. |
| `app/` | FastAPI server, settings, install/provision/update, model acquisition, persistent projects/jobs and application tests. `api.py` registers route modules and middleware; `run.py` owns CLI/server startup; `roop/` contains the swap/render pipeline, processors, enhancers, trackers, compositors, FFmpeg I/O and optional `engine3d/`; `routes_*.py` contains API surfaces; `ui/` is the deprecated Gradio client; `sidecar_keep/` is a separately provisioned service. |
| `face_engine/` | Separately runnable face-engine package with `core/`, `models/`, `pipeline/`, `media/`, `enhancers/`, `server/`, utilities and tests. It is not wholly isolated: the main app imports its model zoo and selected engine/model modules (`routes_model_catalog.py`, provenance and processor adapters). Its standalone server/UI and main-app integrations must be audited separately. |
| `react-ui-v2/` | Intended default workstation. Ten hash routes: Studio, Batch, Library, Face Manager, Models, Editor, Outputs, History, Settings and Live. Own screens, stores, Vite build, render checks and mock/live Playwright suites. Source and V2 lockfile exist; `dist/` and `node_modules/` do not in this worktree. |
| `react-ui/` | V1 client, still served at `/v1/` and imported by V2 through the `@engine` alias for API, selection, queue and telemetry logic. Also the portable bootstrap's UI. Not safe to delete. |
| `web_ui/` | Separate face-engine web control surface, not the deprecated Gradio UI and not the Roop V1/V2 workstation. |
| `roop_3d/audit/` | Tracked historical geometry/model audit material. Its `inventory.md` uses a different old baseline; it is not current runtime or license evidence. Generated local-model discovery data was not opened or treated as current. |
| `portable/` | Portable bootstrap, runner and offline bundle support. It builds `react-ui/`, unlike Pinokio's V2-first install/start path. No bootstrap/download was run. |
| `scripts/`, `tools/` | Cleanup/maintenance, verification, generation, profiling and benchmark utilities. `tools/gen_settings.py` owns settings outputs; `tools/gen_update_manifest.py` owns the update manifest. |
| Root `tests/`, `app/tests/`, `face_engine/tests/` | Root integration/benchmark, main application and standalone face-engine tests. Root `pytest.ini` sets all three discovery roots and `importlib` mode. |
| `benchmarks/` | Historical and checked-in benchmark artifacts/harness material; historical measurements are not new evidence. |
| `docs/` | Policies, development contracts, audit reports, performance evidence and archived material. `docs/audits/` is the existing policy-compliant audit location. |
| `.github/`, `.githooks/` | CI and pre-commit checks. Current CI tests V1, root typecheck and a Python light profile; it does not build/test V2. |

The exact baseline path/mode/object inventory and one-row-per-tracked-path owner map are published with the receipt. The directory-level role map is verified, but the semantic per-file import/build/packaging/test/documentation graph, dynamic references and runtime consumers are **not** complete. Those unknowns remain protected and unclassified for deletion; they are explicit P0A limitations and must be carried to owning stages. They do not make an unverified runtime trace or deletion classification a pass.

### Compatibility matrix and proposed additions

The classification describes the smallest baseline-compatible path for future work, not approval to implement it. Evidence is static unless a test result is named.

| Surface / proposed addition | Classification | Verified compatibility / consumer evidence | Evidence limit |
|---|---|---|---|
| `app/roop` regular file render S1–S4 | `EXISTING_EXTEND` | `core.batch_process_regular` → `ProcessMgr.run_batch_inmem`; final output through `core.finalize_render` and `finalize_output.finalize_render`. Existing pipeline, telemetry and finalizer tests remain the regression boundary. | Not every option or mode was traced through each processor; physical render unavailable. |
| `app/roop` extracted-frame, image, live-camera and distributed paths | `EXISTING_EXTEND` | `core.batch_process_regular`, `routes_livecam.py`, `project_render.py` and `distributed_render.py` are distinct current paths; preserve their existing entrypoints/outputs while extending shared contracts. | No real run across these paths; distributed synthetic suite only. |
| `face_engine` modules imported by the main app | `EXISTING_EXTEND` | `app/routes_model_catalog.py` uses `face_engine.models.zoo`; app provenance, RetinaFace GPU engine and processor adapter also import selected face_engine modules. | Does not prove the entire face_engine package or its model rights are integrated. |
| Standalone `face_engine` server and `web_ui/` | `NOT_APPLICABLE` to the current Roop V2 workstation route contract | Separate face-engine runner/server/UI; retain its own tests and contracts. Main-app imports are listed above and are not permission to delete the standalone surface. | Endpoint/settings reconciliation between the separate server and main app remains incomplete. |
| `react-ui/` shared engine and V1 client | `EXISTING_EXTEND` | V2 imports the V1 `@engine` modules; V1 remains served at `/v1/` and portable bootstrap builds it. Existing mock/API and settings tests exercise this surface. | A static callsite snapshot exists; every route, response schema, dynamic builder and UI state transition is not fully mapped. |
| `react-ui-v2/` workstation | `EXISTING_EXTEND` | V2-first Pinokio path, ten hash routes and shared `@engine` API/store logic; `react-ui-v2/vite.config.js` maps `@engine` to `../react-ui/src` and `@schema` to `app/settings.schema.json`. `src/engine/types.ts` re-exports generated `SwapPipelineConfig`. E2E runs a production V2 build against the V1 mock server. | Build, mock E2E and live backend/browser were not run; V2 route-to-backend completeness is not proved. |
| Existing physical telemetry and final quality gate | `EXISTING_EXTEND` | `stage_telemetry.py`, `/ws/telemetry`, `benchmark/stage0_harness.py`, `benchmark/quality_metrics.py` and `final_quality_gate.py` already exist. Extend their schemas/counters rather than add competing observatories. | No current quality reference run; output verification holes remain. |
| `.fsz3d` archive and versioned packet/report types | `NEW_NECESSARY` | No single current contract satisfying the P1–P5 packet fields was found. Existing `.fsz` V1/V2 readers, face records, tracker types, quality reports and settings schema are migration/adapter inputs. | Contract only; no production type/schema or migrations implemented. |
| `FrameTensorPacket` with explicit lifetime/synchronization | `NEW_NECESSARY` | Existing S1 can use CUDA tensors; S2/S3 also hand off host BGR arrays. No unified ownership/PTS/device/stride packet was found. | Zero-copy claim requires runtime evidence; no packet is implemented. |
| Chunk manifest and truthful job snapshots | `EXISTING_EXTEND` | Existing project checkpoint, segment writer/journal, queue state and `stage_telemetry` provide the persistence/snapshot seams. Add fields/transitions to the authoritative store; do not add SQLite merely to satisfy a name. | Store equivalence and recovery race coverage remain to be audited in P6B/P8F. |
| `app/roop/engine3d` and `roop_3d/audit/` geometry bridge | `EXPERIMENTAL` | `Pipeline3DMM`, projection/pose/raster modules and research audit exist; production `ProcessMgr` has no observed call to the 3DMM pipeline. The shipped `default_config.yaml` sets `use_3d_recon: true` and `use_source_bank: true`, while synthetic settings defaults set both false. The upgrade target remains default-off for 3DMM until P1F/P3C proves rights, calibration and caller integration; the config flag alone is not integration proof. | Historical audit baseline is stale; no asset/calibration/runtime qualification. |

### Endpoint, settings and UI coverage ledger

- `scripts/verification/check_api_mock_parity.py` statically reported **199 backend routes**, **164 V1 mock routes**, and **59 backend vs 19 mock WebSocket frame keys** with explicit `KNOWN_DRIFT`. The check's `MOCK_SERVER` input is only `react-ui/mock-server/server.ts`; its 164 route count is not a complete inventory because it omits the separately installed `mockQueue.ts` registrar and does not resolve Express path parameters to concrete caller paths. It does not prove full request/response schemas, request/response behavior, or V2 consumer coverage. Static source inspection confirms one concrete V1 mock mismatch: `react-ui/src/components/faceswap/ProviderBenchmark.jsx:43` sends `POST /api/settings/benchmark_threads`, and `app/api.py:1733` defines POST, while `react-ui/mock-server/server.ts:2450` defines only GET; the mock's unhandled `/api/*` handler returns 404. No runtime request was made.
- `evidence/P0A-ui-backend-mock-coverage.tsv` compares 330 frontend HTTP-wrapper callsites with the scanner's literal route set: 329 literal methods/paths match a backend route; the computed `/api/${action}` call maps to `pause`, `resume`, `stop`, each present as backend POST routes. The scanner found 313 literal V1 mock matches and 17 unmatched callsite rows across 13 unique surface/method/path expressions. The source-checked supplement `evidence/P0A-mock-route-registration-supplement.tsv` maps 16 of those rows to the separately installed queue routes in `mockQueue.ts` or the `/api/faceset/library/:action` handler; only `POST /api/settings/benchmark_threads` has no V1 mock POST registration and reaches the 404 fallback. Thus 329/330 callsites have a source-identified mock handler, not a verified response contract. The faceset handler returns only `{ok:true}`; queue/API responses, WebSocket consumers, V2 behavior and actual UI acceptance remain unverified.
- V2 source intake ignores backend partial-result fields: `useStudio.addSources` reports every submitted file added even when `/api/source/add` returns `errors` or `unsupported`; `addTargetPaths` similarly ignores `added`/`rejected`, including a valid all-rejected response. `TermsGate` sets `acknowledged` on any terms-fetch failure, although backend `/api/swap` still rejects with 403; no enforcement bypass is established. V2 sends `{name}` to `/api/output/delete`, matching production, while the mock reads `filename`; mock faceset mutations also return `{ok:true}` where V2 delete relies on updated `entries`. These are source/mock-contract findings; no runtime test was run.
- V2 has ten hash routes (Studio, Batch, Library, Face Manager, Models, Editor, Outputs, History, Settings, Live). Its Playwright config runs a production build at `/v2/` through the Vite proxy and the **V1** mock server; tests are mocked, not live API acceptance. Source evidence confirms V2 API consumers under `@engine/api` (including settings, queue, source library, face manager, models, history, projects, outputs and diagnostics). Static consumer inventory is available but does not prove request/response behavior or live UI acceptance.
- `app/settings.schema.json` declares **323 setting keys** generated from `app/settings.py`. `tools/gen_settings.py` also generates the V1 `react-ui/src/components/settingsCatalog.js`; V2 consumes the backend-generated `SwapPipelineConfig` type (`react-ui-v2/src/engine/types.ts` / `types.generated.ts`) and its own `shell/settingsCatalog.js`. Backend settings are exposed through `GET/POST /api/settings` and `GET /api/settings/defaults` in `app/api.py`; V1 and V2 settings screens both read and patch those routes. Tests include `app/tests/test_api_schema_parity.py`, `test_settings_schema.py`, `test_ui2_readiness_glue.py`, and `test_ui2_types_sync.py`.
- The bounded settings audit confirms 323 schema entries (314 defaults, 7 derived, 2 config-only), 58 environment mappings (24 declared live), and 83 UI-metadata entries; the consumer-site ledger is syntax-only, so the complete per-setting requested/effective/active/runtime classification remains open.
- **Default delta:** shipped `app/default_config.yaml` has 166 keys; a read-only `_public_settings(Settings(nonexistent synthetic path))` instance (the constructor path used by `GET /api/settings/defaults`; no HTTP request) returns 322 fields. The exact 326-key union and every value/presence delta are in `evidence/P0A-default-settings-diff.tsv`: 136 equal shared values, 28 differing shared values, 158 response-only fields (including exposed `config_file`), two template-only thread metadata keys, and two schema-only config fields (`perf_stab_chunk_mb`, `perf_stab_streaming`). The shipped template sets `use_3d_recon` and `use_source_bank` true while synthetic defaults set both false. Synthetic values are host/environment-dependent; this host's missing NVIDIA/TensorRT dependencies produced `provider=cpu` and `max_threads=3`. This is constructor evidence, not a live endpoint test.
- `_public_settings` (`app/api.py:1481-1508`) exposes public `config_file` although schema generation excludes it; `/api/settings` (`app/api.py:1510-1588`) accepts it through the `hasattr` path, and `Settings.save()` (`app/settings.py:1839-1842`) writes/replaces that destination. V1 reset-all (`react-ui/src/components/Settings.jsx:162-170,273`) can set it to the synthetic defaults path before whole-state Apply. This is a source-level settings-persistence/path redirection risk; no endpoint execution or permissions/exploitability testing occurred. `perf_stab_chunk_mb` and `perf_stab_streaming` are raw-YAML config-only values read by `run.py` but absent from `Settings.save()` mapping, so settings saves may discard them. Generated types/schema do not enforce all API types/ranges.
- Schema/type parity is not a requested/effective/active/disabled consumer audit. `P0A-settings-text-references.tsv` records textual reference locations for each of the 323 keys in tracked app/engine/UI/config source files; the schema itself is included, so this is a source locator, not proof of active execution. `P0A-settings-consumer-sites.tsv` records direct config-attribute/literal-access syntax across 1,271 Python files (53 keys with attribute sites, 163 with literal config sites) and member/string syntax across 407 UI files (34 keys); text and attribute access can still be dead, indirect, generated, or conditional. Only 83 schema entries carry a `ui` label/section. Derived machine fields, disabled features, legacy keys, non-catalog UI controls and every key's semantic runtime consumer remain to be reconciled. No setting is classified dead based on absence in a screen; this blocks the V4 completeness claim.
- V2’s exact npm scripts are visible in `react-ui-v2/package.json`, but `node_modules`/V2 `dist` are absent. The commands listed in §6 are **manifest-verified**, not runtime-verified. Do not call build/lint/browser gates passed.
- Reproducible baseline snapshots: `evidence/P0A-route-catalog.tsv` is the 211-row union emitted by the existing backend/`server.ts` parity scanner, not a complete V1 mock registry; `evidence/P0A-mock-route-registration-supplement.tsv` records the separately installed queue registrar, the parameterized faceset handler, and one confirmed missing POST route. `evidence/P0A-ui-api-calls.tsv` records 339 static frontend request callsites across 407 tracked V1/V2 JS/TS source files (148 V2, 191 V1/shared; 18 calls use dynamic/non-path expressions); `evidence/P0A-ui-backend-mock-coverage.tsv` contains the method/path match result for 330 HTTP-wrapper callsites; `evidence/P0A-settings-schema.tsv` enumerates all 323 keys with schema type/default/derived/UI metadata; `evidence/P0A-settings-text-references.tsv` lists textual source locations for each key; `evidence/P0A-settings-consumer-sites.tsv` indexes direct Python config and UI member/literal syntactic references; `evidence/P0A-static-import-graph.tsv` records tracked-source imports; `evidence/P0A-dynamic-loader-sites.tsv` records computed loading/eval sites; `evidence/P0A-default-settings-diff.tsv` records the full shipped-template versus synthetic-default key/value/presence comparison. The graph pass scanned 1,445 tracked Python files (0 AST parse errors) and 569 tracked JS/TS files, recording 18,769 syntactic import edges (6,844 resolved to tracked paths; 11,925 external-or-unresolved), plus 89 dynamic-loader sites (39 `importlib.import_module`, 38 `__import__`, 6 `exec`, 4 `eval`, 2 computed JS imports). Reviewer sampling found one false resolution at `app/roop/face_bank.py:400`: the import requests missing `roop.api_state.new_target_reference_face_id`, while the definition is in `app/target_person_state.py:20`; the snapshot row is now unresolved, not mapped to `app/roop/__init__.py`. This correction does not establish runtime reachability or close the remaining static/dynamic graph. These are static syntactic snapshots; blank edges, runtime/plugin/config/resource references, and conditional consumers are not proof of absence. They do not authorize deletion.

The path inventory and module map are deliberately separated from this compatibility ledger: file count reconciliation passes; exhaustive semantic coverage does not.

## 2. Actual S1–S4 processing contract

Logical phases L1 detection, L2 swap, L3 enhancement/composition and L4 finalization are not the repository's physical terminal stages. Enhancement and composition run inside physical S3. `stage4_settings.py` is a look/settings model, not terminal S4.

### Production paths and data handoffs

| Physical stage | Entry and handoff | Current behavior, CPU/GPU and fallback |
|---|---|---|
| S1 — sparse prescan / active ranges | API `api._run_swap` → `core.batch_process_regular` → `ProcessMgr.run_batch_inmem` → sparse scanner (`app/roop/procmgr_batch.py`, `sparse_range_scan.py`). | Conditional for sparse auto-range on regular video. The accelerated scanner uses `NvZeroCopyReader`: NVDEC yields CUDA tensors for luma/cut work; sampled detector frames are converted to host BGR for detector workers. CV2 demux/decode is a fallback. Inactive ranges return the original frame before S3 detection/swap/enhancement. Failed/short scans fail safe to full processing; a valid all-inactive result can remain all inactive. The main S3 decoder is not this zero-copy path. |
| S2 — temporal/identity/SAM2 prepass | Same `run_batch_inmem` entry → `procmgr_tracking` prepass → `ProcessMgr` handoff. | Conditional for temporal mode, identity tracking on real video with targets, or SAM2. Sequential input is host BGR arrays, using the NVDEC FFmpeg reader when available and supported, software FFmpeg or CV2 fallback. Detection can be pooled; tracking consumes in order. Temporal faces, track assignments and track-to-source mapping are the actual in-memory handoff. `stage2_plan.py` is an audit index, not the swap source of truth. Recoverable prepass errors fall back to per-frame detection/matching; fatal CUDA errors are re-raised. |
| S3 — decode, swap, enhance, composite and write | `ProcessMgr.run_batch_inmem` → decode/process/ordered writer in `app/roop/procmgr_batch.py` and `ProcessMgr.py`. | Main decode returns host BGR NumPy frames through FFmpeg/NVDEC raw pipe where admitted, otherwise CV2. Swap models run through configured providers/session pools; crop prep, CV2 alignment/warp/blend/compositing and returned frames are host-side in the inspected path. The regular writer uses FFmpeg, NVENC where eligible, HDR writer or `SegmentedVideoWriter` for resume; software fallback is allowed only through its existing path and errors after frame acceptance surface. No regular ProcessMgr handoff to `NvZeroCopyWriter` was found. Queue/scheduler RAM admission is a bounded-buffer estimate, not a total-job memory guarantee. |
| S4 — file finalization and report | `core.finalize_render` → `finalize_output.finalize_render`; API reads `last_finalize` and sets job status (`app/roop/core.py`, `finalize_output.py`, `app/api.py`). | Probes intermediate streams, checks expected trimmed frame count except stopped runs, carries display rotation, handles VFR retiming and either moves silent output or remuxes selected/original audio via FFmpeg. Final checks are ffprobe header/stream/duration/frame-count/color/audio facts, not a full packet-count and complete decode. Failed outputs retain the intermediate when possible; success removes it. API copies finalizer results into the stage report and fails the job when any finalizer fails. S4 is not a live `stage_telemetry.STAGES` entry: that tuple contains S1–S3; the report uses the last finalizer for multi-output summaries, while any failed finalizer fails the API job. GIF and missing-intermediate routes bypass this finalizer. |

Other routes are distinct and must not be folded into this trace: the extracted-frame/`keep_frames` path uses disk frames and does not produce the same in-memory S1–S3 telemetry; still images and virtual-camera-only jobs do not use ordinary file finalization. The live camera endpoints (`routes_livecam.py`) process a camera/desktop stream and serve JPEG frames; they are not an S1–S4 file render. Headless `.roop` projects enter through `app/run.py --project --render` and `roop.project_render`; `--resume` verifies/reconciles segment journals before headless render. Queue jobs persist in `app/queue.json` and dispatch `_run_swap` directly. The root `run.py` is a separate CLI shim. `roop.distributed_render` is an explicit project CLI (`README.md` documents `python -m roop.distributed_render`): GOP stream-copy slices → one ordinary `run.py --project --render` child per chunk → concat-copy → final audio remux. It validates frame counts/timeline and retains intermediates on errors, but its final join/remux is outside `finalize_output.finalize_render` and does not inherit that finalizer's full checks.

The P0A distributed-render audit found no UI/API/queue caller for the explicit `python -m roop.distributed_render` CLI; it launches child `run.py --project --render` processes that use the ordinary render pipeline. The parent chunk plan is in memory, not a durable per-chunk attempt/lease manifest, and its final concat/mux uses separate checks rather than `finalize_output.finalize_render`; a failed output may remain and block a same-path retry. This is distinct from the regular `SegmentedVideoWriter` `.resume.json` recovery and the queue `.segments` join mechanism. These are source findings only; no multi-GPU render, real media, audio/video output or power-loss test was run.

### OpenCV, CPU work and resource risks

Source-level OpenCV calls in the inspected stage modules include:

- S1 `sparse_range_scan.py`: `VideoCapture`, frame properties/seeks, `resize`, `cvtColor(BGR2GRAY)`, `INTER_AREA` in fallback/scanner paths.
- S2 `procmgr_tracking.py`: `VideoCapture`, frame properties/seeks and BGR→gray conversion on the host path.
- S3 `ProcessMgr.py`/`procmgr_batch.py`/`video_stream.py`: `VideoCapture` fallback, `resize` (`INTER_AREA`, `INTER_LINEAR`, `INTER_CUBIC`, `INTER_NEAREST`), `warpAffine`, `invertAffineTransform`, `transform`, `remap`, `GaussianBlur`, bounding boxes and image encode/decode/write helpers. The production profiler records operation wall times; code inspection identifies host crop/warp/blend/composite and Python scheduling as CPU work, but this audit did not measure a current CPU bottleneck.
- S4 `finalize_output.py`: no OpenCV call was found in the inspected finalizer; FFmpeg/ffprobe owns mux/probe work.

No new leak was reproduced. Known scope risks: scheduler RAM budget is an admission estimate, VRAM samples are device-wide rather than process-only, RSS sampling is not a per-job peak, and distributed worker `retire()` counts can exceed frames actually written when `ROOP_DISTRIBUTED_EMIT` suppresses output. Distributed worker failures deliberately retain chunk artifacts for diagnosis/recovery.

### Telemetry defects and acceptance gaps

- `gpu_frames` increments before `swap_faces`; it means frames past the active-range gate, not confirmed GPU work.
- `neural_inferences` increments before model `Run`; it counts attempts, including failed calls.
- `total_swaps`/published `faces_swapped` increments before source-face checks and face work; it can count attempts, not confirmed pasted faces.
- `swapped_frames` increments before a later `SKIP_FRAME_IF_DISSIMILAR` branch can return `None`.
- In both writer paths, distributed-window frames can call `retire()` even when `should_emit_frame` prevented the actual write.
- `finalize_output` does not perform full output decode/packet verification. `distributed_render` has its own checks but does not invoke the normal S4 finalizer after its final mux.

These are source-level findings; no distributed multi-GPU render or real user render ran. Existing focused anchors include `app/tests/test_stage_telemetry_and_busy.py`, `test_retired_frame_telemetry.py`, `test_stage_report.py`, `test_pipeline_3stage_sync_and_fps.py`, `test_finalize_output.py` and `test_distributed_render.py`.

## 3. Stage 0B deletion manifest

`SAFE_DELETE`: **none confirmed**. Per-file dynamic-reference coverage is incomplete; no tracked path is authorized for deletion by P0A.

| Classification | Baseline disposition |
|---|---|
| `SAFE_DELETE` | Empty. No deletion claim is supported by the current dynamic/build/packaging/test reference coverage. |
| `MIGRATE_THEN_DELETE` | Empty for now. A path may enter only after a unique behavior is proven, migration is tested at every consumer, and the old implementation has no remaining callers. |
| `PROTECTED_DO_NOT_DELETE` | `start_legacy.js` and its `app/ui/` launch path (still selectable/tested); `react-ui/` (V2 `@engine` dependency, `/v1/` client and portable build); `react-ui-v2/` (default workstation); `web_ui/` and face_engine server (separate product); all app/core/processor/route/settings/model files, tests, policies, launcher/install/update/portable paths, generated-schema sources and consumers, face_engine modules reused by the app, `roop_3d/audit/` and `engine3d/` research/tests. All other unverified tracked files remain protected while their references are unresolved; P0B did not establish a safe-delete candidate. |

The stale `docs/REPO_AUDIT_MANIFEST.md` and old `roop_3d/audit/inventory.md` are historical documentation risks, not safe-delete candidates. P0B classified tracked paths using the V5 `KEEP`, `MIGRATE_THEN_REMOVE`, `PROPOSE_REMOVE_PENDING_APPROVAL` rubric. No tracked file was deleted; `SAFE_DELETE` remains empty, and two SVG candidates with no static reference found but dynamic references still `UNVERIFIED` remain `PROPOSE_REMOVE_PENDING_APPROVAL` pending owner approval.

### P0B execution — provisional PASS_WITH_LIMITS (sequential progression only; not release approval)

- No tracked source file was deleted. `SAFE_DELETE` and `MIGRATE_THEN_REMOVE` remain empty; two SVGs remain `PROPOSE_REMOVE_PENDING_APPROVAL` because dynamic references are `UNVERIFIED`. No cleanup target ran against repository, app, or user-data roots; destructive tests used temporary fixtures.
- The current scoped run was `pytest.exe tests/test_cleanup_script.py tests/test_ui_api_surface.py tests/test_api_schema_parity.py -q -rs` from `app/` on the available global Python 3.10 runner (the app venv was unavailable): **42 passed, 7 skipped, 1 warning; 2 scratch-race subtests passed**. The skip log says symlink, nested/root junction, and hardlink fixture creation was unavailable due Windows sandbox privileges. Thus link/junction/hardlink safety is not dynamically verified in this run. The earlier **46 passed / 3 skipped** run and two pre-fix junction reproductions have no retained logs and are explicitly `UNVERIFIED_NO_HASHED_LOG`; do not use them as current gate evidence.
- Cleanup `--help` listed supported targets. The markers command printed `perf` and `gpu`, then logged an ignored `OSError` during teardown despite exit 0. An additional app collection capture exits 3 after 3,830 tests are collected and 161 collection errors follow a missing `torch` import. These additional probes are not referenced in the current P0B receipt.
- Captured V2 lint/build/offline and root typecheck attempts exit 127 with `FileNotFoundError`; they did not complete. V2 lint/build/offline, root typecheck and live launcher route startup remain `UNVERIFIED`; no dependencies were installed. App runtime, authorized benchmark fixture/config and same-config baseline are also unavailable, so no production or post-cleanup baseline claim is made.
- The receipt records an independent reviewer’s static closure only; the reviewer did not run tests or runtime, and no review artifact path is recorded. This does not independently prove the skipped junction cases.
- Hash reconciliation is outstanding. Current `P0B.json` hashes to `919f752e…9b89` while the stage ledger records `515c3000…67df`; the receipt’s P0A dependency digest is `3e61c977…419` while current `P0A.json` hashes to `50d26664…da1c`. The three receipt-recorded reverify-log hashes also differ from current log bytes (tests `41c286…1cd8` vs `81033c…90ab`; help `42bea6…1438` vs `bb4c05…7c6fd`; markers `71d822…80af` vs `e1c49a…b113`). The receipt’s embedded `ledger_validation.evidence_hashes: PASS` is therefore stale. This documentation correction changes the P0B.md digest while the JSON receipt and ledger remain untouched, so the P0B receipt chain is not currently hash-validated. The shared contract’s historical digest is separately marked mutable with a path-specific limitation.

### P0C execution record — historical PASS_WITH_LIMITS claim; current package not accepted

- The media-free synthetic corpus separates calibration and held-out groups by clip, subject and scene; it registers synthetic hard-invariant targets without evaluating application output.
- Six standalone Markdown reference blocks passed **105 checks**; the latest P0C core suite passes **258**, skips **1** Windows symlink test, and reports **3** passing subtests. The stage-ledger tests pass **50** with **1** Windows symlink skip. Pytest emitted an ignored `pyreadline3` teardown `OSError` after each successful test summary.
- The metric helper reports pooled opportunity rates and bootstraps whole clusters while recomputing the pooled numerator/denominator. Corpus policy revision 2 records that estimator before any application or held-out output evaluation. The ledger validator type-checks mutable/gate flags, requires immutable hash-verified artifacts for all L3+ claims, retains rights evidence for model/media/fixture claims, and prevents receipt-level demotion of manifest-required gates.
- Full app collection reports **3,760 collected, 160 errors, exit 3** because the app environment lacks CUDA-enabled PyTorch; the broader caller attempt also encountered missing `scipy`, `onnx` and `insightface`. The failures remain environmental/unverified; dependencies were not installed.
- No regression benchmark or >=600-frame render was run; no authorized media/model/runtime/hardware qualification is claimed. L3/L4/L5 remain `UNVERIFIED`. Review findings have targeted fixes and regression coverage; this historical `PASS_WITH_LIMITS` disposition permits sequential progression only after the P0C receipt and stage ledger validate, and does not approve release. The latest ledger validation currently fails on stale receipt and manifest hashes and unreconciled evidence; P0C cannot advance until the chain is rebuilt and independently reviewed.

## 4. Shared interface contracts for P0D–P5

These are versioned domain contracts to extend existing schemas. They are not claims that the current code implements them. Backend schemas own serialization; TypeScript types are generated from backend/schema sources. Each packet is job-generation-scoped, carries explicit missing/unknown semantics and excludes raw embeddings, local absolute paths and private media from telemetry.

### P0D foundational records

These definitions close the documented interface gaps identified during P0D review. They define required data and safety semantics; they do not certify that a current producer, consumer, or serializer exists. The owning implementation/qualification stages remain P2D (mask ownership), P6D/P8F (final artifact receipt), and P8A (hardware/resource profile).

#### `OwnershipMaskDTO`

- Envelope: `schema_version`, job ID, generation, frame ID, rational PTS/timebase, scene/track IDs, image dimensions, upright display orientation, pixel-centre convention, and a finite transform into the image domain.
- Payload: separate `ownership_mask` (pixels this track may modify) and `protected_mask` (pixels copied from the original plate), each with encoding, dimensions, and content digest; include `qualified | unqualified | unknown`, reason codes, and evidence references.
- Permission is track- and frame-scoped. Protected pixels win on overlap. Missing/unknown masks or transforms mean abstain from compositing; they never become an empty mask or inferred permission. Consumers treat the DTO as immutable. A legacy region adapter must mark its result unqualified unless it can supply track, frame, transform, generation, and evidence.

#### `OutputArtifactReceipt`

- Envelope: `schema_version`, receipt/job/generation/artifact IDs, job-root-relative path, byte length, SHA-256, container, stream records (type, codec, dimensions, pixel format, rational timebase, frame count), and `verification` with status, named checks, verifier/version, timestamp and failure reason.
- The final writer emits the receipt only after finalization, readback, full decode/timeline validation and digest recomputation. The relative path must remain inside the job output root. Missing digest, failed decode, missing required stream/count, or unavailable mandatory check cannot yield `passed`. Older chunk records may reference the receipt; they cannot imply verification by themselves.

#### `ResourceProfile`

- Envelope: `schema_version`, profile ID/time, `complete | partial | unavailable` probe state, host/CPU/RAM, GPU/VRAM/driver, software versions, requirements and installed-inventory digests/status, providers, resource budgets, concurrency limits, and evidence references.
- Each provider records separately whether it is compiled, runtime-usable, and model-qualified (`true | false | unknown`). Configured quality choices have an explicit recorded/unavailable state and digest. A GPU name does not qualify a provider or model. Unknowns stay unknown; the 4070 and 3060 profiles and their quality settings remain separate.

#### `ConfigMigrationReceipt`

- Envelope: `schema_version`, migration ID, source/target settings schema, source and backup digests, status (`planned | backed_up | applied | verified | rolled_back | failed`), preserved unknown-key inventory, result digest, and failure/rollback reason.
- Planning and verification are read-only until an explicit apply action. Backups precede writes, publication is atomic, and rollback restores the verified backup. Never imply a migration or rollback ran from a schema diff alone.

#### `ApiOperationContract`

- Canonical route key is `(method, path, version)`, with request schema, success response schemas, error response schemas, auth/consent requirements, side effects, idempotency semantics and ownership of persistence. Backend and mock implement the same declared operation/version; parity compares normalized request and response schemas and required behavior, not only route names or key presence.
- An absent mock operation is an explicit unsupported capability, not a synthetic success. Runtime parity still needs live route tests; a contract document or generator pass alone does not prove behavior.

P0D completion requires these records to have one serialization authority and actual producer/consumer tests. Until those exist, the definitions are normative handoffs, not runtime evidence.

### `Faceset3DArchive`

- New `.fsz3d` is additive; a valid archive may have `geometry_tier: "none"` and remain usable through the existing 2D path.
- Canonical versioned manifest: archive schema/version, archive/reference IDs, source/model/preprocess namespace and immutable digests, entry paths/byte lengths/SHA-256, pose/camera/coverage metadata only when qualified, geometry tier, creation/migration lineage, rights/provenance/scope. Unknown optional fields survive round-trip; unsupported required versions fail closed.
- `.fsz` V1/V2 readers remain supported through an adapter that preserves original records and stored embedding namespace; no vector conversion or cross-model identity-space coercion. Validate ZIP path/member/size/hash limits before publishing. Rights status is not inferred from filename or hash.

### `DetectionInteractionPacket`

- Required schema version, job/generation, frame ID, rational PTS/timebase, scene/track IDs, detector/model/config digest, coordinate-space and transform, half-open box, visible landmarks each tagged `observed | imputed | missing`, raw detector score, calibrated confidence/uncertainty, visibility and explicit `unknown` state.
- `roll`, `yaw`, `pitch` are finite degrees in normalized `[0,360)` under a declared camera convention; they are descriptive until calibrated. Depth ordering is relative, per-frame and uncertainty-qualified, never metric by implication. Optional SAM 2.1 instance mask records include model/artifact digest, instance ID, frame transform and mask digest; missing/unlicensed model is `unknown`, not an empty foreground.
- Detection, identity association, user target intent, frame visibility and pixel-edit permission remain distinct. A predicted/imputed observation never alone authorizes a swap.

### `FrameTensorPacket`

- Frame ID, rational PTS/timebase, decode and display indices, dimensions, pixel format/color domain, dtype, shape/strides, ROI, coordinate transform, device/backend, producer/consumer ownership, generation and synchronization/lifetime token.
- Payload is either a bounded host CPU buffer or a same-process CUDA/DLPack handle with explicit device identity and producer/consumer event/lifetime. Raw pointers are not cross-process transport. Zero-copy is claimed only when runtime evidence proves no intervening copy; CPU fallback remains an explicit equivalent semantic path.

### `QualityParityReport`

- Schema/version, baseline/candidate identifiers, fixture/config/model digests, evidence level, actual provider/precision, reference mode, frame/PTS scope and per-frame failures.
- Metrics include `ssim`, `lpips`, and `id_cosine` only when the metric is rights-cleared, namespace-compatible and meaningful for the fixture. Include mask/coordinate semantics, visible/eligible denominator, actual applied-source result, protected-pixel result, fallback precision/reason and `passed`. Unknown/zero denominators are unavailable, never a pass; perceptual or identity scores alone do not certify authorization or output.

### `ChunkManifestRecord`

- Domain record includes schema, job/generation, plan/input/settings digests, immutable `[start,end)` display-frame interval, PTS/timebase, expected count, attempt, state, lease owner/fencing generation, relative artifact ID/path, artifact digest, start/end timestamps, verification and failure reason. State transitions and commit idempotence are authoritative; worker retries cannot double-count.
- The inherited V4 label specifies a 500-frame SQLite-WAL ledger. V5 P8F makes roughly 500 frames a candidate granularity and SQLite WAL optional pending the existing journal/manifest audit. Therefore this record contract is locked, while 500 is a starting target and a new SQLite backend is **not** mandatory absent a demonstrated gap and safe migration. No file/database atomicity claim is allowed.

### `JobTelemetryEvent`

- Versioned full snapshot with monotonic `snapshot_seq`, job ID, generation, worker/device, monotonic timestamp, actual stage, committed/accepted/verified counters kept distinct, total or explicit unknown, requested/active provider, fallback/error reason, resource scope and output-verification state.
- V4 calls for 10 Hz. Treat 10 Hz as a maximum/target event rate, not a requirement to synthesize updates. Existing telemetry is about 4 Hz and change-driven; preserve it until P5/P8 measures an increased rate. UI accepts newer full snapshots across dropped sequence numbers only for the same job/generation and never equates 100% processed frames with verified output.

## 5. API, settings, install and rights boundaries

- `api_access.AccessControlMiddleware` (`app/api_access.py:75-113,172-205`) guards `/api` and `/ws`. Static auth audit: default mode binds loopback, allows missing Origin, and does not require a token; exposing it through a proxy/tunnel would leave APIs unauthenticated. Origin validation trusts local hostnames regardless of scheme/port and compares nonlocal hostname to `Host` hostname without a configured-host allowlist. Share mode binds `0.0.0.0`, emits plain-HTTP URLs, prints/passes a per-process bearer token and accepts query tokens for guarded routes; the UI cookie is HttpOnly/SameSite=Strict but not Secure. `/ws/frames` can stream live/target-clip frames, so hostname-only Origin validation creates a conditional cross-origin WebSocket/DNS-rebinding exposure where an attacker can satisfy the hostname rule; share mode still requires the token. Malformed Origin/Host parsing can raise `ValueError` (availability concern, not a proven bypass). Existing tests do not cover hostile same-host origins with scheme/port mismatch, share-cookie WebSocket use, all WebSocket routes, malformed headers, or proxy behavior. No browser, DNS, proxy or runtime test was run. `/ws/telemetry` sends change-driven snapshots with heartbeat. Static search found no SSE `EventSource`/`text/event-stream` implementation. The parity script checks route/key shape with allowlisted drift; it is not complete request/response behavioral parity.
- `/api/swap` checks configuration readiness, intended-use acknowledgement, current processing/benchmark state, target/source availability and normalized identity selection. `routes_queue.queue_start` checks queue/runnable/current-processing/benchmark state and dispatches `_run_swap` directly. That direct path bypasses the `/api/swap` intended-use refusal; exact backend term/consent enforcement across queued/CLI/live-camera routes remains an open P7A security finding. Queue start **does** have a benchmark guard; no benchmark-bypass defect is claimed.
- The P0A queue/project audit found three high-risk source paths: `project_checkpoint.finalize_inputs()` skips inputs that were pending before `complete_hashes()` even if hashing remains pending, while `_run_swap` catches finalizer exceptions and continues; `verify_and_recover_segments()` joins checkpoint `file` values to `seg_dir` and may `os.remove()` an invalid tail without containment validation; and `routes_queue._save()` swallows persistence errors while enqueue handlers return success snapshots. Other source risks include clearing an in-flight job without cancelling its worker, generic join without common completion/provenance checks, segment join setting `ok=true` even when `verify.ok=false`, and stale project segment prefixes. These findings were not runtime-reproduced, no queue/project state was opened, and P0A remains read-only; defer any fix to its owning stage after P0A acceptance.
- `POST /api/target/face_bank` defaults to `apply=true`; `FaceBank.apply_to_globals` imports `roop.api_state.new_target_reference_face_id`, while the matching definition is in `app/target_person_state.py`. Static evidence says the default apply path is broken; no runtime reproduction was possible. Preserve as a baseline bug for an owning stage, do not patch during P0A.
- Main app settings source is `app/settings.py`, generating `app/settings.schema.json` and V1 `react-ui/src/components/settingsCatalog.js`; V2 has a generated type export/check. Each option still needs requested/effective/active consumer tracing before claiming full settings coverage.
- Pinokio `install.js` installs backend requirements, builds V2 and V1, provisions torch and support packages, and copies `default_config.yaml` only when `app/config.yaml` is absent. `start_react.js` verifies/builds both clients then starts one Python/FastAPI server. `portable/bootstrap.py` builds V1 only. V2 package/lock are present but omitted from update `SENSITIVE_FILES` and `update_manifest.json`; live `update.js` calls `update_manager.py sync`, while the `apply` wiring check looks for `apply`. CI tests V1, not V2. The V2 `verify-build.mjs build` guard fails on a nonzero `npm run build` even when a stale `dist` exists; V1 runs its precheck, `npm run build`, then a presence-only `dist/index.html` check, so Pinokio's continuing shell can accept an old V1 dist after a failed build. This is a static packaging risk; no updater, install, build or network action ran.
- The Pinokio install/update/start flows use `npm ci` with `npm install --legacy-peer-deps` fallbacks, weakening lock enforcement after a failed clean install. The portable bootstrap targets V1 only and may reuse an existing V1 dist; its bundle path downloads uv, FFmpeg and wheels, with no archive digest/signature verification found in the read-only audit. `docs/development/UPDATE_CONTRACT.md` and `docs/development/ENVIRONMENT_CONTRACT.md` contain stale or contradictory descriptions of the live `sync`-based update path and entrypoint. Static packaging audit only; no install, download, network or runtime action ran.
- Application code is AGPL-3.0; model/checkpoint grants are separate. The seven-file model integrity manifest has no rights fields and does not cover every selectable, prewarmed or hub-downloaded asset; `face_engine` metadata does not provide a universal runtime rights admission path. The read-only rights audit found multiple selectable weights with unknown/upstream-only terms and mismatched model names/records; no upstream terms were fetched or verified. `app/roop/utilities.py:954-1022` assigns an unverified SSL context globally in `conditional_download`, conflicting with `app/roop/model_integrity.py:19-31`'s verified-TLS-first description; this is a source-level transport concern, not a network-tested result. P1A/P1B must block unknown/restricted artifacts from strict-free installation and runtime. This is a source audit, not a legal opinion.
- Faceset V2 pose contract is incomplete in the inspected source: `app/roop/faceset_v2.py:735-793` writes no `pose_bank`/`pose_bins` although an adjacent comment names them, and the reader defaults an absent bank to `{}`. Existing tests refer to `FaceSet.select_reference_index`/pose fields and import `pose_source_selector`, for which no implementation surfaced in the assigned source search. `final_quality_gate.py` separately requires `pose_bank`, but no production caller was found. This is a static writer/reader/test-contract discrepancy; tests were not run.
- Geometry audit: `app/roop/engine3d/contracts.py:12-20,109-197,220-264` returns mutable arrays/mappings despite frozen dataclasses, while `app/roop/engine3d/pose_solver.py:1467-1494` caches topology/rigidity certification by `asset_hash`; mutation after validation can leave the hash unchanged (caller immutability is unverified). Render-buffer validation (`app/roop/engine3d/contracts.py:320-341`, `pipeline_3dmm.py:140-155,364-398`) checks shapes/finiteness/ranges but not positive covered depth, barycentric consistency or face-ID membership. `app/roop/engine3d/pipeline_3dmm.py:266-428` catches only a narrow exception set, so unexpected stage/checkpoint errors propagate instead of returning passthrough. These are source facts plus caller-impact inference; synthetic tests were not run.
- `app/setup_3drecon.py:26-39` is described as a dependency check but invokes pip on ImportError, sets success without retrying imports, and can change the environment; it was not run.
- `engine3d.Pipeline3DMM` and its capability registry are not connected to `ProcessMgr`; `use_3d_recon` is forwarded/stored without an observed call to that pipeline. Treat geometry as optional/unqualified until P1F/P3C; do not claim current production 3D reconstruction.

- Face Engine integration audit: `app/api.py:6683,6705` imports/mounts the model-catalog router unconditionally, whose imports initialize `face_engine` and ONNX Runtime before the API thread starts (`routes_model_catalog.py:7`; `face_engine/__init__.py:6-18`; `face_engine/core/execution.py:34`); missing/unimportable FE dependencies can therefore block main-app startup. FE README independence (`face_engine/README.md:4`) conflicts with reverse imports from `app.core`/`roop` (`face_engine/core/trt_compiler.py:278-300`; `face_engine/media/capturer.py:399-415`; `face_engine/pipeline/provenance.py:33-37,152,179`); `face_engine/core/trt_compiler.py:278-300` computes a precision-surgeon graph then resets it to the source graph before engine creation. App and FE model registries/cache roots differ (`app/model_manifest.json`; `face_engine/core/config.py:118,159-161`); `app/roop/retinaface_gpu_engine.py:143-152` tries FE `ensure()` before app-copy fallback, creating a source-level first-use download path. FE license metadata is descriptive rather than runtime authorization (`face_engine/core/registry.py:88,182-200,218-235`). The app wrapper's CPU provider chain does not establish CPU-capable FE inference, and nonfatal detector failures can become empty detections (`app/roop/retinaface_gpu_engine.py:126-141,334-377`; `app/roop/face_util.py:1634-1655`). `face_engine/pipeline/provenance.py:33-37` can return a fixed fallback hash with API `status: ok` (`app/api.py:7229-7238`) after profiler failure. All are source findings; no app launch, network or model execution was performed.
## 6. Baseline environment, commands and evidence

### Environment and limits

Windows x64; Python 3.10 runner available but no app virtual environment and missing torch/FastAPI/psutil; Node 26/npm 11 available but no Node modules or V2 build; RTX 4070 desktop present; no RTX 3060 Laptop is available in this worktree. System FFmpeg is available. `app/config.yaml` and expected `app/facesets/RECODE_STATUS.md` are absent. No user media, facesets, models, config contents, caches or outputs were opened or modified. No package was installed, no network request/update/bootstrap was run, and no actual render was run.

### Exact available commands

Run from repository root unless noted. These commands are read from current project scripts/CI; **execution is not implied**:

```powershell
# CI Python light profile; CI sets ROOP_TEST_LIGHT=1 and installs app/requirements-ci.txt
$env:ROOP_TEST_LIGHT = "1"
python -m pytest -m "not gpu" -q -p no:cacheprovider -rfE

# Full Python suite only in the qualified app environment after collection/dependency preflight
& .\app\env\Scripts\python.exe -m pytest

# V2: first establish the root TypeScript prerequisite used by V2 typecheck
npm ci
Push-Location react-ui-v2
npm ci
npm run lint
npm run typecheck
npm run types:check
npm run atier:check
npm run verify:atier
npm run verify:offline
npm run test:render-checks
npm run build
npm run test:e2e
# Opt-in only against a disposable authorized live backend; this can render/change state
npm run test:e2e:live
Pop-Location
```

V2 requires Node `^20.19.0 || >=22.12.0`; `typecheck` reads `../node_modules/typescript`. `test:e2e` uses the built UI and mocked API; live E2E is a separate destructive/long-running test. `npm run test:render-checks` comprises `test:v2fx`, `test:studio` and `test:stage6`. Python full tests cover `app/tests`, root `tests` and `face_engine/tests`; markers/fixtures vary. CI does not establish V2 or GPU correctness.

### Baseline command results

| Command/check | Result | Level / limitation |
|---|---|---|
| `cd app && py -3.10 -m pytest --collect-only -q` | Exit 3; 3,744 collected, 160 collection errors. | Baseline collection failure; one root is a test importing `verify_trt_fps.py`, which exits because CUDA PyTorch is absent. |
| `ROOP_TEST_LIGHT=1 py -3.10 -m pytest -m "not gpu"` | Exit 2; 3,888 items, 40 collection errors, 290 skipped, 232 deselected. | Light profile is not a green suite; missing modules and runtime dependencies remain. |
| `PINOKIO_HOME="$PWD/.superpowers" py -3.10 -m pytest app/tests/test_stage_telemetry_and_busy.py::Registry -q` | 8 passed. | L1 registry only. |
| `PINOKIO_HOME="$PWD/.superpowers" py -3.10 -m pytest app/tests/test_distributed_render.py -q` | 31 passed. | Synthetic FFmpeg and stubbed orchestration; no multi-GPU hardware evidence. |
| `python scripts/verification/check_api_mock_parity.py` | Pass: 199 backend routes, 164 mock routes, telemetry drift allowlisted. | Static route/key parity, not full schema/behavior parity. |
| `python tools/gen_update_manifest.py --check` | Pass at baseline. | Does not prove live Update action uses manifest-gated `apply`. |
| `python tools/gen_settings.py --check` | Pass; warnings/fallbacks for missing `nvidia`, `torch`, `psutil`. | Generator consistency only. |
| 12 root launcher JavaScript files, each `node --check <file>` | Pass. | Syntax only; not Pinokio runtime. |
| `app/tests/test_finalize_output.py` light profile / non-light run | 15 skipped in light profile; 15 failed without it because `torch` is missing through `util_ffmpeg`. | S4 unit/runtime behavior blocked by environment. Synthetic `tmp_path` media only. |
| V2 build, lint, Playwright, live app/render, hardware A/B | Not run. | `node_modules`, V2 `dist`, app venv/config/models and RTX 3060 are unavailable; user media was not authorized/accessed. |

No current L3–L5 output, browser or hardware result is claimed. Historical benchmark reports are not current measurements.

## 7. Ordered stage map and dependency contract

Stages execute in this topological order; any mandatory blocker stops dependent implementation. Each stage requires its own JSON and concise Markdown receipt with actual assignments, paths, commands/results, evidence hashes, gates, fallback/rollback, reviewer and chief approval. `end_sha` remains null until the user's single final commit. Stage receipts never certify their own implementation.

| Stage | Dependency / handoff | Required outcome |
|---|---|---|
| P0A | Baseline SHA and repository policies | Audit packet and receipt recorded; semantic/runtime gaps remain `UNVERIFIED` and carry forward. P0B proceeds with no source deletions. |
| P0B | P0A | Reproduce baseline and perform only evidence-backed, non-destructive source hygiene. |
| P0C | P0A–P0B | Freeze authorized calibration/held-out evidence, independent numerical oracles and receipt validator. |
| P0D | P0A–P0C | Reproducible isolated environments, integration contracts, test lanes and rollback discipline. |
| P1A | P0D | Rights-first, artifact-level strict-free/restricted/blocked register. |
| P1B | P1A | Content-addressed, fail-closed artifact acquisition and offline runtime admission. |
| P1C | P1A–P1B, P0D | Reproducible installer/offline profile and truthful supported-host matrix. |
| P1D | P0 corpus, P1A–P1C | Versioned `.fsz3d` and compatible `.fsz` archive/embedding contract. |
| P1E | P1D | Explicit, recoverable, non-destructive local migration. |
| P1F | P1B/P1C and geometry/math contracts | Optional geometry/UV bridge only after rights, asset and calibration qualification; otherwise disabled. |
| P1G | P1D–P1F | Asset/source mapping, local privacy and portability handoff to P2. |
| P2A | P0 corpus, P1 contracts | Measured detector/observation baseline and bounded safe rescue. |
| P2B | P2A, P1 geometry contract | Visibility-qualified alignment with explicit observed/imputed state. |
| P2C | P2B, P1 rights/namespace | User intent, identity namespace, track continuity and frame eligibility remain distinct. |
| P2D | P2C | Ownership receipt and immutable protected-pixel masks for P3. |
| P3A | P2D, P1 rights/archive | Actual swapper adapters and applied-source proof. |
| P3B | P3A, P2 ownership | Qualified compositor with hard protected-pixel invariants. |
| P3C | P3B, P1F optional-geometry gate | Capability routing; no unqualified engine becomes active. |
| P4A | P3 output | PTS/scene-aware temporal policy preserving target motion and eligibility. |
| P4B | P4A, P2–P3 | Independent applied-source evidence and failure-aware manual review. |
| P4C | P2–P4B | Frozen cross-pillar challenge matrix and quality lock before acceleration. |
| P5A | P0 contracts, P4C | Canonical action/job/selection state and truthful generation-aware previews. |
| P5B | P5A | Offline accessible V2 shell and route completeness. |
| P5C | P5B | Twelve functionally equivalent, independently reviewed workstation styles. |
| P5D | P5C | Bounded motion/diagnostics and safe render governor. |
| P5E | P1 rights/capabilities, P4 evidence, P5D | Honest Model Center, render observatory, review and recovery surfaces. |
| P5F | P5A–P5E | Independent browser/API/UI verification; mocked results remain L1/L2. |
| P6A | P1 archive, P5 state | Versioned project/render plan and headless/UI parity. |
| P6B | P6A | Durable per-job lifecycle, retry, partial result and recovery ownership. |
| P6C | P2–P5, P6B | Private review/QC event workflow from actual failure evidence. |
| P6D | P6A–P6C | Frame-exact media, audio/color semantics and final artifact contract. |
| P7A | P5–P6 and P1B | End-to-end consent, local data privacy, process isolation and API trust. |
| P7B | P6D, P7A | Verifiable synthetic-media disclosure/content binding. |
| P7C | P1C/P6D/P7B | Transactional update, rollback, SBOM and signed release manifest. |
| P7D | P0–P7C | Release-candidate CI, benchmark provenance and explicit support matrix. |
| P8A | P7D and all earlier qualified profiles | Hardware/provider/precision admission and pinned device profiles. |
| P8B | P8A | One byte/lease budget governing CPU, host, GPU and codec resources. |
| P8C | P8B, P2 contracts | Lossless-in-decision S1/S2 work reduction and measured coverage. |
| P8D | P8C, P3/P4 quality lock | Minimum-copy S3 only with parity and actual provider evidence. |
| P8E | P8D and frozen quality corpus | Sustained, bounded quality-first performance governor. |
| P8F | P6D/P7B/P8E | Durable S4, final media verification and recovery; existing journal is audited before any SQLite migration. |
| P8G | Every prior receipt | Independent physical validation and final release verdict; no later stage. |

**Cross-pillar locks:** P1 rights precede acquisition and every model-dependent claim; P1 archive/identity namespaces precede P2; P2 observation/ownership precedes P3 composition; P3/P4 quality lock precedes P8 tuning; P5 UI consumes authoritative backend contracts and cannot invent success; P6 output verification precedes P7/P8 release; P7 is a prerequisite to P8. RTX 4070 and RTX 3060 Laptop are independent profiles; RTX 3060 is unavailable here and TensorRT is not admitted there under current policy.

## 8. P0A findings, unresolved items and release risks

| ID / severity | Finding and evidence | Owning gate / disposition |
|---|---|---|
| R1 / Critical | Many selected/prewarmed weights lack artifact-level rights fields or have unknown/restricted terms; project AGPL does not grant weight rights. | P1A/B: fail closed; no strict-free distribution or model fetch claim until full dependency closure is admitted. |
| R2 / High | Queue can dispatch `_run_swap` without `/api/swap`'s intended-use acknowledgement (`routes_queue.py::queue_start/_run_one`, `api.py::trigger_swap/_run_swap`). Queue does check benchmark-running state. | P7A: enforce project-scope admission at the shared backend boundary and test queue/CLI/live routes. No P0A code change. |
| R3 / High | FaceBank default apply path imports missing `roop.api_state.new_target_reference_face_id`; definition is in `target_person_state.py`. | Owning P1G/P5/P6 stage must fix at shared source and add caller test. Baseline bug only. |
| R4 / High | Pinokio Update uses `update_manager.py sync`, not manifest-gated `apply`; V2 package/lock omitted from sensitive manifest; CI does not test V2. | P7C/P7D; no update command executed. |
| R5 / High | V2 source exists but no build/dependencies; mock/static route tests are not live app tests. | P5A–F; no V2 support claim until build, browser, API and live gates pass. |
| R6 / High | S4 tests are blocked by missing `torch`; existing finalizer probes headers rather than full decode; distributed final mux bypasses normal finalizer. | P6D/P8F; require actual final-file decode/packet/audio/color/hash verification. |
| R7 / High | S3 telemetry counts attempts/eligible frames as GPU/inference/swap/retired outcomes. | P5E/P8C/P8D; separate requested, accepted, committed and verified counters. |
| R8 / High | P0A inventory owner file marks per-file dynamic references `UNVERIFIED`; no safe-delete claim is supported. | P0A/P0B: keep uncertain paths protected. P0B left dynamic references unverified and did not establish a safe-delete candidate; its receipt/hash chain still requires reconciliation. |
| R9 / High | `P0AFinalReview` returned `BLOCKED` under the prior strict progression policy; all 15 specialist audits returned and factual corrections are recorded. | Preserve the review result; do not repeat unchanged review. Carry unresolved findings to owning stages; block only the affected unqualified capability or release scope. |
| R10 / Medium | `use_3d_recon` is forwarded/stored but no production `Pipeline3DMM` call was observed; historical 3D audit is stale. | P1F/P3C: optional/default-off until actual licensed assets/calibration and integration proof. |
| R11 / High | `model_integrity` covers a narrow manifest; some download helpers have weaker digest/TLS behavior, and app/face_engine registries overlap. | P1A/B: trace all acquisition/load paths and verify exact assets; no network used in P0A. |
| R12 / High | No current authorized user fixture/config and no physical RTX 3060 Laptop in this worktree. | P0D onward: use synthetic tests where permitted; mark mandatory real-device/held-out gates BLOCKED/UNVERIFIED, never fabricate. |
| R13 / Medium | Historical repo audit manifests and 3D inventory do not match the current baseline. | P0B: update only after current evidence and owner review; do not delete historical evidence in P0A. |
| R14 / High | Project input-hash finalization can skip still-pending hashes; segment recovery can delete an invalid checkpoint-selected path outside its directory; queue persistence errors can be swallowed while enqueue returns success. | P6D/P8F persistence/recovery owners; no repair or destructive test during P0A. |
| R15 / High | Settings API accepts public `config_file` updates without schema validation and `Settings.save()` uses that path; V1 reset-all can select the synthetic defaults path. Two raw-YAML stability keys are omitted from the save map. | P0A finding; assign remediation to the owning settings/security gate after acceptance; no endpoint or write test performed. |
| R16 / High | Default API access relies on loopback only; share-mode bearer is process-lived over plain HTTP; Origin matching ignores scheme/port and leaves conditional WebSocket exposure. | P7A: harden and test access boundary; source-level conditional risk, no browser/DNS/proxy validation. |
| R17 / High | Face Engine is an unconditional main-app startup dependency, has reverse imports despite its standalone claim, and its TensorRT compiler discards the precision-surgeon graph before engine construction. | P0A finding; preserve the app/standalone boundary and assign verification/fix to the owning integration stage after acceptance; no runtime test. |

### P0A gate

**BLOCKED; do not progress to P0B.** `P0AFinalReview` returned `BLOCKED` under the prior strict progression policy, and the current required review check remains a historical `FAIL` against older hashes. The current receipt is `BLOCKED`; the latest validator reports 12 P0A errors. Factual corrections—18,769 import edges (6,844 resolved; 11,925 external/unresolved), the defaults delta, specialist coverage, and the `.jsx` benchmark citation—remain recorded. The settings comparison is in `docs/audits/2027-v5/evidence/P0A-default-settings-diff.tsv`. Semantic references, 323 settings' active/effective meanings, API/config-path behavior, queue/project integrity, V2/live contracts, Face Engine risks, and runtime evidence remain source-level findings or `UNVERIFIED`; carry each to its owning stage. Missing runtime dependencies/config/build, authorized fixtures, and physical hardware are `UNVERIFIED`, not passes. `SAFE_DELETE` is empty and uncertain paths remain protected. No application source, user media, or owner config was changed or accessed; no L3–L5 render/hardware qualification or release approval is claimed.
