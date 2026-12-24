# Face tracking, alignment and smoothing: every call site (stage 0, 2026-12-24)

What a render uses today, what else exists, and what must go or be redirected before stage 5. Line numbers are those of
commit `eee65d4`. "No caller" means a search of `app/`, `face_engine/` and `run.py`, leaving out tests and `app/tools`,
found no import or call. It is not proof that an outside script does not use it.

## 1. The path a video render takes

### Pre-pass (Stage 2), `ProcessMgr` through `TrackingMixin` in `app/roop/procmgr_tracking.py`

| Step | Where | Uses |
|---|---|---|
| Entry | `_precompute_temporal` 3131 | everything below. SAM 2 masks (stage 2): `_run_sam2_prepass` reads its result through `sam2_runs.shots_from_tracks` and follows it with `samurai_sentry.py`; the old frame-0 pass is gone |
| Find and link faces | `_precompute_tracks` 356 | `temporal_tracker.TemporalFaceTracker` 96, `association_cost` 83 |
| Carry a lost face by optical flow | 805, 839 | `flow_coast.FlowCoaster` 84, `flow_backend.select` (since stage 1: NeuFlow v2, else NVOF or OpenCV LK; made at the first lost face) |
| Join broken tracks | `_stitch_tracks` 1888, `_absorb_occlusion_fragments` 2077 | |
| Give each track a source face | `_assign_track_sources` 2293 | `temporal_identity` 4013 to 4163 |
| Fill gaps | `_interp_face` 3474, `_coast_track_gaps` 3551 | `temporal_state_machine.ConfidenceAwareInterpolator` 3477, 3809; `tracker.FaceTracker` 3588, 3631 |
| Smooth landmarks | `_build_temporal_faces` 3696 | `one_euro` 3701, `temporal_stabilizer` 3702, `KalmanKpsStabilizer` 3921, `temporal_smoother` 3924, `one_euro_vec` 3932 |
| Store the result | `_seal_trajectory` 3332 | `trajectory_cache` 3338 |

Output: `_temporal_faces`, `{frame: [Face]}`, with `_track_id` (4230), `_interpolated` and `_coasted` on each face.

- Point tracking (tracking stage 3): `TrackingMixin._run_point_stage` runs after SAM 2 and before the faces are saved. It
  writes `kps`, `_stabilized_affine`, `pose`, hidden parts of the dense points and the box, and marks the face
  `_points_tracked`. The render places the crop with `_stabilized_affine`: whoever changes `kps` after the pre-pass must
  move that matrix too, and must keep the autorotate turn for the check after the swap.

### Swap and paste (Stage 3)

| What | Where |
|---|---|
| Per-thread geometry smoothing | `ProcessMgr._apply_stab` 4255, engine made at 4357: `roop/temporal_stabilizer.TemporalStabilizer`; else `procmgr_stabilization` |
| Identity, occlusion and colour over time | `ProcessMgr` 847 to 857: `temporal_identity`, `temporal_occlusion`, `temporal_smoother`, `TargetAppearanceStabilizer` |
| Mask smoothing | `one_euro.MaskStabilizer`, `mask_fusion.FusionMaskStabilizer`, `occlusion_mask.TemporalMaskSmoother` (through `one_euro.py` 869) |
| Restorer smoothing | `one_euro.EnhancerStabilizer` |
| Expression smoothing | `expression_restorer.DeltaSmoother` |
| Reset at a cut | `scene_detector.flush_pipeline_temporal_buffers`, from `ProcessMgr` 2589 and 4381 |

`_apply_stab` returns at once for a face marked `_stage2_geometry`. That mark is what stops landmarks from being
smoothed twice. A new tracker must set it, or Stage 3 smooths its output again.

### Other live users

- Face scan before a render: `scanner.TemporalPrePassScanner`, from `routes_angle_scan.py` 206.
- Live camera: `live_mode.py` 268, its own optical flow, from `virtualcam.py` 20.
- Trajectory page and resume: `routes_trajectory.py` 19, `stage_checkpoint.py` 241.

## 2. Second implementations, by risk

| Code | State today | Before stage 5 |
|---|---|---|
| `processors/frame/face_swapper.py`: `_GLOBAL_TRACKER` 1462, `_GLOBAL_SMOOTHER` 879 | The render only imports it to reset it (`scene_detector.py` 103). Module-wide state, shared by all jobs | Remove the state and the reset together |
| `temporal_state_machine.py`: `TemporalStateMachineTracker` 368, `EpipolarStereoTracker` 876 | No caller. `ConfidenceAwareInterpolator` in the same file **is live** | Keep the interpolator, drop the trackers |
| `optimized_prepass.FacePrepass`, `vectorized_pipeline.py` | Not used by a render. Only `optimized_processor` and `vectorized_pipeline` use the pre-pass | Do not build the new tracker here; retire |
| `optimized_processor.py` | Live only for its GPU buffer pools: `core.py` 672, `Enhance_GPENRealistic`, `Enhance_RestoreFormerPPlus`; also `benchmark_comparison.py` | Move the pools out first |
| `adaptive_detector.py` (own tracks, 256) | Only through `face_util.get_adaptive_faces` 3014, which nothing calls | Retire |
| `geometric_alignment.TemporalGeometryStabilizer` 192, 606 | No caller | Retire |
| `processors/frame/temporal_stabilizer.TemporalMatrixStabilizer` | No constructor call; an optional attribute in `onnx_swappers.py` 202, 561 | Retire. Shares its file name with the live `roop/temporal_stabilizer.py` |
| `xseg3_optimizer.TEMPORAL_STABILIZER` 581 | No user outside its module | Retire |
| `face_matte.build_matte`, `MatteSmoother` 378 | No caller | Retire or reconnect on purpose |
| `engine3d/`: `contracts.TrackState`, `blender_temporal`, `flow_wrinkle`, `pipeline_3dmm` | Used only inside `engine3d` | Do not adopt `TrackState` as the shared track type without a decision |

## 3. `face_engine/`

A separate product with its own tracking in `face_engine/pipeline/tracker.py`: `SceneCutDetector` 78,
`LucasKanadeTracker` 132, `StridedFaceTracker` 361, `TemporalFaceTracker` 550, `RobustByteTracker` 816. Its own server
(`server/processing.py` 221 to 250) and `boosted/retinaface_gpu.py` 194 use them. The app imports the detector, model list,
stereo and provenance code from `face_engine`, never its tracker.

Two classes are called `TemporalFaceTracker`: `app/roop/temporal_tracker.py` (live in the app) and the one above. An
import from the wrong package would run without an error.

## 4. Rules for the next stages

1. Replace inside `procmgr_tracking._precompute_tracks`, and keep the `_temporal_faces` format and marks.
2. Get weights through `roop.tracking_models.weight_path`. Do not import `tapnet.tapnextpp.votsp2026.tracker`: it downloads
   to `~/.cache/tapnextpp` without a check. `test_tracking_stage0.py` enforces this.
3. NeuFlow v2 runs in FP16 (`PRECISION_POLICY.md`), and only as `flow_backend.NeuFlowV2Backend`. Anything loaded for the
   pre-pass registers with `model_lifecycle.hold_for_stage("stage2", ...)`; `_precompute_temporal` frees it. The hook is not
   in `unified_runtime_scheduler.py`, because nothing imports that file: renders use `runtime_scheduler.py`.
   TAPNext++ needs 91 ms per frame and 2.5 GB, too slow to run on every frame.
4. Compare with `benchmarks/tracking_stage0_baseline.json` on the same photos and GPU.

## 5. What the baseline shows

| Scene | Result today |
|---|---|
| Motion blur, 44 of 240 frames blurred | No dropouts, but 14 track-number changes and 85 ghost faces: a blurred face starts a second track, which then drifts on alone |
| Everything below the eyes covered, 64 of 240 frames | No errors. There is nothing left to gain in this scene |
| Two people crossing, 72 of 240 frames overlapping | 1 identity swap, 2 number changes, 5 ghost faces, 9 dropouts (all while overlapping, some with the person fully hidden) |

An earlier version of the blur scene switched blur on in a single frame. The pre-pass took that for a scene cut 7 times
in a clip without cuts, and every cut ends all tracks. The scene now builds the blur up gradually; real clips with
sudden blur, such as whip pans or flashes, are worth a check in a later stage.

Stage 1 (NeuFlow v2) follows 68 lost-face frames of the blur scene instead of 14, and every number in the table stays the
same: the second track is started by the linking step (`association_cost`), which does not read the flow result. That is
the place for the next stage to change. Known limit: a face that goes from sharp to smeared by 60 px in one single frame can
be carried about 20 px wrong; a blur that builds up over three frames is not affected.
