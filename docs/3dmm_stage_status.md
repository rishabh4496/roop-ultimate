# 3DMM Stages 1–7 — Repository Audit and Handoff

## Decision

**Stages 1–7 have isolated CPU reference modules; production asset/calibration qualification and application integration remain blocked.** `docs/3dmm_math_spec.md` is the normative coordinate/data/precision contract. `app/roop/engine3d/` is not imported by active swap paths, workers, routes, UI, or model loaders. `Pipeline3DMM` is an injected, default-off, fail-closed reference; it does not switch the application engine.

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

## Isolated Stage 1–7 artifacts

- `app/roop/engine3d/contracts.py`: validated calibration, barycentric mapping, model tensors/rig, and typed identity/track/render/diagnostic records.
- `app/roop/engine3d/projection.py`: frozen `C`, head-camera/pivot transforms, finite-safe projection, Brown–Conrady chain, crop homographies, near clipping, camera-Z ordering, perspective interpolation, Jacobian, and smoothstep.
- `app/roop/engine3d/capabilities.py` and `cache.py`: explicit provider/asset records, canonical cache key, per-shot calibration serialization, and atomic versioned JSON metadata.
- `app/roop/engine3d/fixtures.py`: deterministic synthetic ellipsoid head mesh and six-vertex, three-joint metric articulation fixture with independent UV seam indices; test-only, not production assets.
- `topology.py` and `kinematics.py` implement topology validation, sparse cotangent/harmonic masks, SO(3) numerics, asset-order hierarchy/LBS, and posed normals. `uv_baker.py` and `pose_solver.py` are the isolated Stage 2B and Stage 3 CPU references.
- Stages 3B–7 are also implemented as isolated CPU references: `oral_sync.py`, `oral_warp.py`, `oral_layer.py`, `mesh_collision.py`, `eye_kinematics.py`, `eye_clearance.py`, `rasterizer.py`, `surface_relight.py`, `flow_confidence.py`, `flow_wrinkle.py`, `blender_temporal.py`, `poisson_solver.py`, `optics_occlusion.py`, `guided_compositor.py`, `pipeline_3dmm.py`, and `checkpoint.py`. `Pipeline3DMM` is injected, default-off, and fail-closed; no active app route imports it.
- `app/tests/test_engine3d_projection.py` and `test_engine3d_contracts.py`: math, asset validation, registry semantics, and cache tests.
- `app/tests/test_3dmm_pose_solver.py`: Stage 3 synthetic pose, articulation, observability, crop/distortion, contour, and temporal gates.

## Stage 3 implementation status

- `pose_solver.py` accepts only a role-qualified target `IdentityState` whose beta, neutral mesh, asset provenance, and model hash agree. It partitions configured rigid, articulated, dynamic-contour, and separately mapped rigid-head-contour observations. Rigid landmarks and every vertex of each rigid-contour edge's adjacent faces are rejected if any non-root skinning, expression, or bounded pose-corrective influence can move them.
- Stage A initializes from robust PnP and fits only `Q,t` with full calibrated projection, crop/distortion Jacobians, normalized Cauchy IRLS, local SO(3) updates, damping, true-loss acceptance, rank/condition/inlier gates, and a target-shape lock. Optional Stage A rigid-head contours use a separate edge map, invariance certificate, visible Z-buffer, frozen per-iteration correspondence, and point-to-line robust loss; they cannot reuse articulated contour chains. Stage B freezes `Q,t,beta_tgt` and fits only qualified jaw/expression variables from articulated landmarks and dynamic visible semantic contour edges.
- TMJ slide is an asset-local engineering approximation behind an explicit qualification flag; default solver does not claim anatomical accuracy. Missing rear evidence yields degraded/lost or bounded short-gap pass-through. No hidden landmarks or yaw threshold synthesize a pose.
- `TrackState` retains all jaw components; temporal angular/translation priors decay with confidence and reset on cuts, invalid time, long gaps, near-pi ambiguity, or predicted confidence below the configured gate. Calibration not marked `calibrated` produces degraded status.
- This is a NumPy CPU reference using OpenCV PnP and SciPy articulation optimization. No production face model, detector mapping, eye/neck/ear rigid-anchor validation, collision/closure sweep, GPU path, renderer, or active-engine integration has been qualified.

## Test baseline and Stage 1 checks

Before Stage 1 edits, the light repository suite was run with the host Python 3.10 test runner and the app environment's installed site-packages on `PYTHONPATH`:

- `ROOP_TEST_LIGHT=1 python -m pytest -q app/tests tests -m "not gpu"`: **collection failed (exit 2)** with **25 pre-existing collection errors**, **296 skipped**, and **232 deselected**. The errors are stale test imports of modules removed from current HEAD (for example `roop.orientation`, `roop.one_euro`, `roop.face_3d_recon`, `roop.procmgr_stabilization`, `roop.pose_source_selector`, and removed temporal modules). The repository audit manifest records the same 25-error baseline. This is not attributed to Stage 1.
- `app/env/Scripts/python.exe -m pytest` could not start because pytest is not installed in that application venv. The standalone installer contract was therefore run directly with the app venv's Python: `app/env/Scripts/python.exe app/tests/test_standalone_install.py`: **5 passed** before edits.

After implementation, focused Stage 1 tests passed: `test_engine3d_projection.py` and `test_engine3d_contracts.py` reported **20 passed**; `compileall -q app/roop/engine3d` exited **0**; `app/env/Scripts/python.exe app/tests/test_standalone_install.py` reported **5 passed**. Existing FaceSet workflow tests (`test_faceset_manager.py`, `test_faceset_names.py`, `test_build_faceset_v2.py`, `test_source_faceset_mapping.py`) reported **47 passed, 3 subtests passed, 1 warning**. The separate `test_faceset_v2.py` run failed during collection because it imports missing `POSE_BINS` and `POSE_MATRIX_CELLS` names from the unchanged `roop.faceset_v2` module; this is a pre-existing test/source contract mismatch, not caused by Stage 1. The full light suite baseline remains blocked by its 25 collection errors.

## Stage 2 implementation and verification

- `kinematics.py` implements scaled FP32-or-better 6D rotation conversion, explicit invalid/fallback status, Rodrigues exponential, principal logarithm with near-pi eigenaxis fallback and reconstruction checks, geodesic error, left/right Jacobians and updates, near-SO(3) SVD projection, PCA prior scaling, asset-order pose correctives, hierarchy transforms, parent-frame offsets, LBS, and posed normals. Exact rest poses bypass redundant skinning accumulation to preserve rest identity.
- `topology.py` validates independent UV indexing, manifold edge incidence, winding, degenerate faces, components, and normals; it builds sparse cotangent stiffness and FP64 harmonic masks with exact pins, protected unanchored components, and normalized positive fallback when clamping disconnects the graph.
- A deterministic six-vertex, three-joint metric fixture uses a nonzero root index and unordered parent references. It is synthetic test geometry, not a production head model or license/provenance substitute. `articulate()` requires `model_units='m'`; no local production asset was qualified.
- `uv_baker.py` fits source shape across accepted fixed-intrinsics views with per-view pose, jaw, and expression; it uses PnP when pose is absent, robust face-normalized landmark fitting, view holdout gates, and visible semantic contour correspondences. Target beta/albedo changes only on an explicitly qualified target keyframe; unqualified target frames reuse one frozen state or a separately cached uncertain model prior. Uncertainty/provenance survives an unqualified frozen target state. The baker consumes authorized RGB stills or view sets, including images read through the existing V1/V2 `.fsz` reader, and never writes the source archive; its cache code version is `stage2b-uv-baker-v4.3`.
- Atlas baking decodes declared transfer/range/color metadata into effective linear RGB, fits effective l=0..2 SH with a fixed-reference gauge and positive shading gate, and fuses per-channel robust visible texel observations through a view-local z-buffer. `uv_albedo` and observed confidence remain separate from the optional inferred layer; completion stays within chart adjacency. Missing rear texels remain unknown by default. Cache keys include model, authorized image/metadata, calibration/crop, identity/keyframe, config, and code version; writes are atomic.
- Final focused command (`test_3dmm_kinematics.py`, `test_engine3d_projection.py`, `test_engine3d_contracts.py`): **46 passed, 0 failed, 0 skipped**. No warnings in the final run. `compileall -q app/roop/engine3d app/tests/test_3dmm_kinematics.py`: **exit 0**. `app/env/Scripts/python.exe app/tests/test_standalone_install.py`: **5 passed**.
- Stage 2B gate: `app/tests/test_3dmm_uv_baker.py` reports **12 passed**. The five-view synthetic fixture (0, ±45°, ±90°; independently varied SH/exposure) printed shape error **0.00002**, held-out median reprojection **0.0000 px**, measured-texel median albedo error **0.00050**, observed atlas coverage **25.12%**, and shape condition **1.0**. This is an oracle fixture result, not a production identity or rear-coverage claim.
- Affected regression command covering the UV baker, 3DMM contracts/projection/kinematics, and V1/V2 FaceSet callers: **105 passed, 3 subtests passed, 1 pre-existing FastAPI/OpenTelemetry deprecation warning**. `compileall -q app/roop/engine3d/uv_baker.py app/roop/engine3d/contracts.py app/roop/faceset_v2.py`: **exit 0**.
- Runtime listing from the gate: ORT reported TensorRT, CUDA, and CPU providers on this workstation; the baker used its NumPy CPU path only (`gpu_execution=False`). No GPU execution was tested.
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

## Stage 3 verification

- `app/tests/test_3dmm_pose_solver.py`: **27 passed** in the final focused pose run. Synthetic gates cover 0/35/70° yaw and 0/0.2/0.4 rad jaw, 60/80/100° profiles with visible rigid anchors plus separately certified Z-buffered silhouette edges, crop/distortion finite differences and noisy observations, planar/collinear PnP, bad-view/near-plane rejection, contour hysteresis and switching, LM rejected trials, target beta isolation, 0→180→360° observed-oracle rotation, and short-gap pass-through versus lost state.
- Across the nine yaw/jaw oracle cases: maximum geodesic pose error **1.68e-8°**, maximum normalized reprojection median **4.60e-10**, maximum jaw-angle error **1.40e-8 rad**, and maximum scaled-Jacobian condition **17.68**. Median reported solve time was **0.145 s** per 146-vertex synthetic fixture; nine calls took **1.22 s** wall time on this host Python 3.10 CPU run. The 0/35/70° fixtures at 0.2 rad jaw had rank 6, confidence **1.0**, and diagnostic coverage **0.667**; that coverage is the mean of the configured rigid/articulated/contour evidence slots (no contour slot was populated), not UV or surface-area coverage. This is not a production latency estimate.
- Combined focused command (`test_3dmm_pose_solver.py`, `test_3dmm_uv_baker.py`, `test_3dmm_kinematics.py`, `test_engine3d_projection.py`, `test_engine3d_contracts.py`): **85 passed**. `compileall -q app/roop/engine3d app/tests/test_3dmm_pose_solver.py`: **exit 0**.
- ORT listed TensorRT, CUDA, and CPU providers; this solver executed only its NumPy CPU path with OpenCV PnP and SciPy least-squares. No GPU execution or real detector/asset calibration was tested. Full-turn rotation results use fully observed synthetic rigid landmarks; the separate no-evidence test returns pass-through at 0.1 s and lost at 0.4 s. Neither result establishes rear tracking or production accuracy.

- Calibration caveat measured in the synthetic fixture: multiplying both focal entries by **1.3** while falsely retaining `metric_quality="calibrated"` still passed the reprojection gate but shifted estimated depth from **0.720 m to 0.934 m** (rotation error **0.465°**, normalized median reprojection **0.00291**). Marking the same calibration `assumed` degrades the result. The solver cannot certify wrong intrinsics from the same view; calibration provenance remains a production requirement.

## Stages 3B–7 implementation status

- **Stage 3B:** confidence-weighted lip contact and oral transfer; FP64 backward thin-plate-spline warp with analytic Jacobian/domain/fold checks; validity-aware premultiplied oral-layer sampling; deterministic AABB-BVH collision checks. Stage B pose updates roll back on invalid lip/teeth intersections or orientation; missing geometry remains explicitly unchecked.
- **Stage 4:** binocular gaze fitted from pupil reprojection with robust loss and directional priors; hidden-eye state decays with unknown status; ellipsoid/lid clearance violations roll back the full eye-geometry update.
- **Stage 5:** calibrated camera-space z-buffer rasterization with near clipping and perspective-correct attributes; surface relighting uses linear-light SH and rejects unanchored free components.
- **Stage 5B:** crop-aware forward/backward flow confidence; wrinkle transfer subtracts low-frequency illumination and the reference wrinkle field before applying the residual to the shadow-blended base. These are CPU references only; the injected `FlowStage` has no production adapter in the active app. `flow_tracking_residual` compares observations against the already-locked rigid pose and must not update pose.
- **Stage 6:** per-track One-Euro filtering on SO(3) and pivot translation; multiband blending and screened-Poisson edge energy with fixed-target boundaries. Unscreened components without a fixed boundary are rejected.
- **Stage 6B:** float-linear protected compositing, guided filtering, exposure/blur/defocus handling, and deterministic intensity-noise seeds bound to project, shot, track, frame, PTS, and config.
- **Stage 7:** strict ordered injected stages, per-track history, `RenderBuffers`/asset validation, identity-bound atomic checkpoints, and default-off fail-closed behavior. No UI selector or production route was added.
- Focused CPU gate after Stages 3B–7: `app/tests/test_3dmm_*.py`, `app/tests/test_engine3d_projection.py`, and `app/tests/test_engine3d_contracts.py` — **230 passed, 4 subtests passed**. This does not test a production asset, GPU execution, or active-app 3DMM rendering.

## Stage 3+ qualification blockers

1. Obtain a production head asset with explicit provenance/rights and a verified local path; validate topology, independent UV faces, PCA bases/stddevs, joint hierarchy, skin weights, landmarks, units, and rig origin from the actual file.
2. Decide calibrated scale/intrinsics, distortion/rectification policy, shot-ID/crop metadata location, and unknown-focal uncertainty/refinement criteria. Do not label assumed scale metric.
3. Resolve the existing detector model's offline provisioning separately; no Stage 1 change was allowed to alter that active load path.
4. Repair or quarantine the pre-existing deleted-module test collection failures before relying on the full repository suite.
5. Qualify target detector-to-asset maps, camera metadata, jaw basis/TMJ slide and collision/closure limits, and actual visible contour chains before production use; retain explicit visibility, confidence, timestamp/reset, and `Q @ C` rules.


## User-supplied Chehra candidate audit (REA)

- REA statically inventoried the supplied bundle (19 files, 3 directories); no model code or pickle was executed. `chehra.npz` contains 5,023 vertices, 9,976 triangles, 300 shape directions, 100 expression directions, 36 pose-corrective directions, and a five-joint LBS rig. The 51-, 68-, and 105-point landmark embeddings passed structural checks for in-range face indices and normalized barycentric coordinates.
- Provenance conflict: the bundle's `LICENSE_AND_ATTRIBUTION.md` says no SUPR assets are included, but `metadata_json.npy` labels the final 100 expression directions as `SUPR_head`. The official [SUPR license](https://supr.is.tue.mpg.de/license.html) restricts use to non-commercial purposes and prohibits redistribution without written permission. The complete asset is not commercially qualified without permission or a clean replacement. The official [FLAME Open Model License](https://flame.is.tue.mpg.de/modellicense.html) permits CC-BY-4.0 use of FLAME 2023 Open with attribution, but also lists restrictions on fake or misleading content; intended face-swap use requires review.
- The bundle contains no UV/albedo atlas, separate eye/oral meshes, explicit unit field, or detector-specific landmark map. `chehra.py` reads NPZ with `allow_pickle=False` but has an unrestricted pickle fallback; only the NPZ path was inspected. No asset was copied into the application.
- Production integration and real K5 render validation remain blocked by the asset license/interface gaps and missing calibrated camera intrinsics/scale. The pipeline remains default-off and fail-closed.
**Stages 1–7 CPU references are implemented in isolation.** Stage 2B and Stage 3 synthetic oracle results and limitations are recorded above; the focused Stages 3B–7 gate also passes as recorded above. Production asset/calibration qualification, GPU qualification, complete rear appearance, photorealism, and active-engine integration are not claimed; the legacy engine remains off.
