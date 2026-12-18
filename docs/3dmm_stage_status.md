# 3DMM Stages 1–2 — Repository Audit and Handoff

## Decision

**Stage 1 contract is frozen; Stage 2 topology and kinematics are implemented in isolated CPU reference modules.** `docs/3dmm_math_spec.md` is the normative coordinate/data/precision contract. `app/roop/engine3d/` is not imported by active swap paths, workers, routes, UI, or model loaders. The Stage 2 modules do not render faces or switch the application engine; other stage modules remain future interfaces.

## Repository and workflows inspected

- The working tree was clean on `main...origin/main` before Stage 1 edits. The repository audit manifest identifies HEAD `019c14d` (`docs/REPO_AUDIT_MANIFEST.md`). No production source, settings, UI, installer, model, or active swap path was modified for this stage.
- Active image path: `core.batch_process_regular` → `ProcessMgr.run_batch` → `process_frames`; decoded images are passed through `ProcessMgr.process_frame` / `process_face`, with crop alignment in `face_util.align_crop` (`app/roop/face_util.py`) and current mask/color/enhancer/composite processors. Preview uses `core.live_swap` and a dedicated `ProcessMgr`; webcam processing uses the live-camera route and latest-frame mailbox.
- Video runs through `ProcessMgr.run_batch_inmem` in `app/roop/procmgr_batch.py` when eligible; extracted-frame/legacy fallbacks remain. The default unified scheduler is gated. Batch Matrix strategies in the active React flow include one-to-many, grouped, per-file matrix, Cartesian, sequential, and split-target ranges; queue submission is atomic. Pause/cancel are cooperative, checkpoints are atomically written, segmented output has manifests/journals and CLI resume, while queue jobs do not automatically resume after restart. Distributed GOP encoding is a separate `roop.distributed_render` CLI. These are audit observations, not changes or new test claims.
- UI serving in `app/api.py` defaults to React UI 2.0 when its built index exists, otherwise React UI 1.0. `start_react.js` builds the supported clients. Fonts are vendored locally in both React source trees; no remote CDN/font link was found. Legacy Gradio is frozen. No UI default was changed.
- `.fsz` V1 root-level PNG archives remain supported. V2 adds `metadata.json` while retaining root PNG members; `FORMAT_VERSION=2` metadata validation is strict. Existing V1/V2 tests cover migration, checksums, round-trip, and reference lookup. Stage 1 does not alter that schema.
- Queue, checkpoint, distributed-render, live, batch-matrix, faceset, and standalone-install test layouts were inspected. No active workflow was redirected to `engine3d`.

## Actual geometry, landmarks, and assets

- The live alignment is a five-point `SimilarityTransform` plus `cv2.warpAffine` (`app/roop/face_util.py:2064-2145`), called by `ProcessMgr.process_face`. It is 2D crop alignment, not PnP or mesh rendering.
- `ProcessMgr.initialize` asks InsightFace for `landmark_2d_106` by default; it adds `landmark_3d_68` only when `refine_landmarks` is enabled (`app/roop/ProcessMgr.py:1215`). The common enrichment code calls `_refine_kps_from_68` when enabled (`app/roop/face_util.py:1282-1286`). No 98-point or 468-point implementation was found. Iris detection is a pixel-darkness heuristic in `expression_fidelity.py`, not eye-mesh geometry.
- `ProcessMgr.reshape_jaw_frame` uses 2D TPS; masks and foreground occlusion are image-space; current color transfer and enhancement operate on crops. There is no active camera-space mesh renderer or z-buffer.
- Inspected local `app/models` and `app/roop/assets`: no FLAME/head mesh, UV face texture, eye mesh/clearance asset, or integrated renderer was present. `identity_directions.npz` is an embedding-direction asset, not an albedo atlas. No asset was downloaded, generated as a purported production model, or renamed.
- The local InsightFace package calls `ensure_available('models', 'buffalo_l', root=...)`; its `storage.py` delegates to a downloader using `requests.get` against the InsightFace GitHub release URL. The expected `app/models/buffalo_l` pack was absent in the inspected install. This is **pre-existing runtime download behavior** and is not changed here because the Stage 1 instruction forbids altering the active swap path. Stage 1 adds no model downloads. A truly offline clean install remains blocked until the app's existing detector-model provisioning is handled in a separate approved change.
- Existing audit records concerning remote FLAME licensing are not local asset provenance. The locally generated fixture is explicitly marked synthetic, with no production rights claim.
- Provider evidence is limited to the app's preflight/runtime listing. Provider names or the cached hardware capability snapshot do not establish a validated 3D model/session, performance, or output quality. The new registry records a provider listing separately from model validation.

## Stale geometry settings and archive

`angle_maths.md` declares itself archival content for deleted code. Its old pose/rotation conventions are not used as the Stage 1 contract. `app/config.yaml` contains `use_3d_recon: true`, but the active `ProcessMgr` does not read it; the historical option is not evidence of a working 3D engine. `app/setup_3drecon.py` is a stale installer-like script, not an integration hook. No settings, defaults, or UI controls were changed.

The active 3D integration seam is after target-face observations and before crop-space face swap/compositing, with calibration, landmarks, source identity, and target track passed as independent inputs. That seam is only documented; Stage 1 does not insert a branch into it. `docs/REPO_AUDIT_MANIFEST.md` also records known HEAD issues, including stale imports in video batch code and deleted-module test collection errors; Stage 1 leaves those unrelated runtime defects untouched.

## Isolated Stage 1–2 artifacts

- `app/roop/engine3d/contracts.py`: validated calibration, barycentric mapping, model tensors/rig, and typed identity/track/render/diagnostic records.
- `app/roop/engine3d/projection.py`: frozen `C`, head-camera/pivot transforms, finite-safe projection, Brown–Conrady chain, crop homographies, near clipping, camera-Z ordering, perspective interpolation, Jacobian, and smoothstep.
- `app/roop/engine3d/capabilities.py` and `cache.py`: explicit provider/asset records, canonical cache key, per-shot calibration serialization, and atomic versioned JSON metadata.
- `app/roop/engine3d/fixtures.py`: deterministic synthetic ellipsoid head mesh and six-vertex, three-joint metric articulation fixture with independent UV seam indices; test-only, not production assets.
- `topology.py` and `kinematics.py`: implemented topology validation, sparse cotangent/harmonic masks, SO(3) numerics, asset-order hierarchy/LBS, and posed normals. `uv_baker.py`, `pose_solver.py`, `oral_sync.py`, `eye_kinematics.py`, `surface_relight.py`, `flow_wrinkle.py`, `blender_temporal.py`, `optics_occlusion.py`, and `pipeline_3dmm.py` remain typed future protocols.
- `app/tests/test_engine3d_projection.py` and `test_engine3d_contracts.py`: math, asset validation, registry semantics, and cache tests.

No engine switch, UI control, installer download, external font, runtime model load, or active swap-path edit was added.

## Test baseline and Stage 1 checks

Before Stage 1 edits, the light repository suite was run with the host Python 3.10 test runner and the app environment's installed site-packages on `PYTHONPATH`:

- `ROOP_TEST_LIGHT=1 python -m pytest -q app/tests tests -m "not gpu"`: **collection failed (exit 2)** with **25 pre-existing collection errors**, **296 skipped**, and **232 deselected**. The errors are stale test imports of modules removed from current HEAD (for example `roop.orientation`, `roop.one_euro`, `roop.face_3d_recon`, `roop.procmgr_stabilization`, `roop.pose_source_selector`, and removed temporal modules). The repository audit manifest records the same 25-error baseline. This is not attributed to Stage 1.
- `app/env/Scripts/python.exe -m pytest` could not start because pytest is not installed in that application venv. The standalone installer contract was therefore run directly with the app venv's Python: `app/env/Scripts/python.exe app/tests/test_standalone_install.py`: **5 passed** before edits.

After implementation, focused Stage 1 tests passed: `test_engine3d_projection.py` and `test_engine3d_contracts.py` reported **20 passed**; `compileall -q app/roop/engine3d` exited **0**; `app/env/Scripts/python.exe app/tests/test_standalone_install.py` reported **5 passed**. Existing FaceSet workflow tests (`test_faceset_manager.py`, `test_faceset_names.py`, `test_build_faceset_v2.py`, `test_source_faceset_mapping.py`) reported **47 passed, 3 subtests passed, 1 warning**. The separate `test_faceset_v2.py` run failed during collection because it imports missing `POSE_BINS` and `POSE_MATRIX_CELLS` names from the unchanged `roop.faceset_v2` module; this is a pre-existing test/source contract mismatch, not caused by Stage 1. The full light suite baseline remains blocked by its 25 collection errors.

## Stage 2 implementation and verification

- `kinematics.py` implements scaled FP32-or-better 6D rotation conversion, explicit invalid/fallback status, Rodrigues exponential, principal logarithm with near-pi eigenaxis fallback and reconstruction checks, geodesic error, left/right Jacobians and updates, near-SO(3) SVD projection, PCA prior scaling, asset-order pose correctives, hierarchy transforms, parent-frame offsets, LBS, and posed normals. Exact rest poses bypass redundant skinning accumulation to preserve rest identity.
- `topology.py` validates independent UV indexing, manifold edge incidence, winding, degenerate faces, components, and normals; it builds sparse cotangent stiffness and FP64 harmonic masks with exact pins, protected unanchored components, and normalized positive fallback when clamping disconnects the graph.
- A deterministic six-vertex, three-joint metric fixture uses a nonzero root index and unordered parent references. It is synthetic test geometry, not a production head model or license/provenance substitute. `articulate()` requires `model_units='m'`; no local production asset was qualified.
- Final focused command (`test_3dmm_kinematics.py`, `test_engine3d_projection.py`, `test_engine3d_contracts.py`): **46 passed, 0 failed, 0 skipped**. No warnings in the final run. `compileall -q app/roop/engine3d app/tests/test_3dmm_kinematics.py`: **exit 0**. `app/env/Scripts/python.exe app/tests/test_standalone_install.py`: **5 passed**.
- An initial Stage 2 run caught the nominal FP32-π logarithm sign ambiguity; the near-pi informative threshold was tightened and the final focused run passed. The full light repository suite was not rerun; its recorded pre-existing baseline remains 25 collection errors, 296 skipped, 232 deselected. The separate stale `test_faceset_v2.py` import mismatch is unchanged.
- CPU-only geometry microbenchmarks on the host Python 3.10 environment (five repeats; median per call; no rendering or GPU claim):

| Operation | Synthetic input | Median |
|---|---:|---:|
| SO(3) exponential | batch of 1,000 FP32 vectors | 0.1595 ms |
| SO(3) logarithm | batch of 1,000 FP32 matrices | 0.3780 ms |
| LBS rest pose | 6 vertices, 3 joints | 0.3007 ms |
| LBS articulated pose (non-identity joint rotation) | 6 vertices, 3 joints | 0.3114 ms |
| Topology audit | 34 vertices | 0.6191 ms |
| Harmonic mask bake | 34 vertices | 1.1064 ms |

- Torch CPU autograd was exercised at zero for exponential/logarithm and on regular 6D input. No CUDA/GPU provider path, production asset, actual-model rigid landmark sweep, or end-to-end swapping performance was tested. The active engine default and all existing application routes remain unchanged.

## Stage 3+ qualification blockers

1. Obtain a production head asset with explicit provenance/rights and a verified local path; validate topology, independent UV faces, PCA bases/stddevs, joint hierarchy, skin weights, landmarks, units, and rig origin from the actual file.
2. Decide calibrated scale/intrinsics, distortion/rectification policy, shot-ID/crop metadata location, and unknown-focal uncertainty/refinement criteria. Do not label assumed scale metric.
3. Resolve the existing detector model's offline provisioning separately; no Stage 1 change was allowed to alter that active load path.
4. Repair or quarantine the pre-existing deleted-module test collection failures before relying on the full repository suite.
5. Keep the frozen pivot, `Q @ C`, visibility, confidence, mask, and timestamp/reset rules authoritative when implementing later pose fitting, rendering, and temporal stages.

**Stage 2 CPU math is implemented. Production asset qualification, GPU qualification, and active-engine integration are not claimed.**