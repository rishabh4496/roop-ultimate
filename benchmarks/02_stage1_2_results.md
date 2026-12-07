# Phase 2 results: startup, TensorRT provider hygiene, Stage 1, Stage 2

Branch `perf/pipeline-optimization`. Baseline: `benchmarks/01_baseline_audit.md` (commit `0d5f79e`).
Workload: the user's clip, frames 0-2999, headless `run.py --project <slice>.roop --render`, RTX 4070, a fresh
project id per run so the Stage 1/2 cache can never short-circuit a measurement. Same machine, same models, same
engines, nothing else running.

## 1. Verdict in one paragraph

One real defect was found and fixed: the TensorRT precision probe built a TensorRT `Builder` (about 4 s each) twice
during startup. Startup falls from **51.3 s to 40.4 s** and the whole job from **217.9 s to 204.6 s (-13.3 s, -6.1%)**,
with output unchanged within the run-to-run noise floor and a bit-identical Stage 2 hand-off. The rest of the brief's
premises did not survive measurement: no TensorRT rebuilds, no CPU fallback, Stage 1 already decodes on NVDEC and
detects sparsely, the Stage 2 checkpoint is already compact columnar binary, and Stage 2 is bound by its two
detector workers, not by Python loops. For those items the right change is **no code change**, and the evidence is below.
The 50,000-frame budget (30 min) is **not** met by Phase 2: Stage 3 is 107 of 205 s and is Phase 3's.

## 2. Before / after (two runs each; mean of the two; seconds)

| Stage | Baseline run 1 / run 2 | After run 1 / run 2 | Baseline mean | After mean | Delta |
|---|---|---|---|---|---|
| Startup (launch -> Stage 0) | 52.62 / 50.03 | 40.99 / 39.80 | 51.33 | **40.40** | **-10.9 s (-21%)** |
| Stage 0 (source identity) | <0.01 / <0.01 | <0.01 / <0.01 | ~0 | ~0 | none |
| Stage 1 (sparse pre-scan) | 7.51 / 7.55 | 7.69 / 7.53 | 7.53 | 7.61 | none (noise) |
| Stage 2 (tracking pre-pass) | 43.43 / 43.35 | 41.92 / 41.38 | 43.39 | **41.65** | **-1.7 s (-4.0%)** |
| Stage 3 (render) - not touched | 108.86 / 106.81 | 106.69 / 108.13 | 107.84 | 107.41 | none (noise) |
| Stage 4 (verify + remux) | 1.61 / 1.85 | 1.58 / 1.72 | 1.73 | 1.65 | none |
| Teardown | 2.75 / 2.75 | 2.52 / 2.55 | 2.75 | 2.54 | none |
| **Total, launch to exit** | 220.28 / 215.50 | 204.78 / 204.46 | **217.89** | **204.62** | **-13.3 s (-6.1%)** |

Stage windows are read from the log markers in `render.log` (`tools/render_marks.py`); the baseline rows are
re-extracted from the same two baseline logs with the same script, so the columns are comparable. Baseline noise
between its two runs was 0.2% on Stage 2; the two after runs differ by 1.3% on Stage 2.

Stage 2's 1.7 s gain was seen in every run with the new code (41.2, 41.8, 41.9, 41.4 s against 43.4 and 43.35 s)
but its cause was not isolated; the probe change is the only edit that runs before it.

**Cold-cache TensorRT build time: not measured.** `ROOP_TRT_CACHE_DIR` is not honoured on the render path
(a render with it pointed at an empty directory wrote nothing there and ran as fast as the warm one,
71.2 s vs 72.2 s for a 300-frame window). A genuine cold number needs the user's 30 GB engine cache moved
aside, which was deliberately not done. Nothing in this change alters what is built or when.

## 3. Output parity

| Check | Result |
|---|---|
| Stage 2 hand-off sidecar, new code vs baseline (`tools/parity_stage2.py`, 4,485 faces) | face count identical; plan, shots and track assignments identical; **bbox IoU min 1.0**; **landmark and keypoint max error 0.0 px**; det-score delta 0.0; embedding cosine min 0.9999999999990 |
| Final video, after run 1 vs baseline | PSNR 53.92 dB avg (min 50.54), SSIM 0.99734 |
| Final video, after run 2 vs baseline | PSNR 53.78 dB avg (min 50.53), SSIM 0.99725 |
| **Null control: after run 1 vs after run 2 (same code, same input)** | PSNR 53.81 dB avg (min 50.51), SSIM 0.99727 |

The renders are not byte-identical to the baseline, but neither are two runs of the same code: the difference
between new and old (53.78-53.92 dB) is the same as the difference between two identical runs (53.81 dB), so the
change adds nothing measurable (Stage 3 and its encoder are the source of the run-to-run variation). The Stage 2
hand-off, which this phase could affect, is exactly identical.

Tests: full suite `pytest app/tests tests` = 7,894 passed, 34 skipped, 10 xfailed, **3 failed, none caused by
this change**: `test_api_access::LauncherCarriesTheToken` fails identically with the change stashed;
`test_phase_harness_contracts::...hides_its_tests_from_unittest` names two older modules
(`test_enhancer_stab_release.py`, `test_face_matte.py`); `test_project_io_nle::test_autosave_controller_writes_on_demand`
passes alone with and without the change and failed in the full run on an rmtree-on-a-symlink cleanup.

## 4. Task by task

### Task 1 - startup and TensorRT provider hygiene (changed)

* **Defect (fixed, commit `89899ba`):** `HardwareProfiler._precision_capabilities` built a TensorRT `Builder` on
  every call and was reached twice per startup through two separate caches (`Settings._HARDWARE_CACHE`,
  `_SHARED_PROFILES`). It is now a memoising wrapper: one in-process memo, plus a small JSON file under
  `models/runtime_profiles/` named by the engine cache namespace (GPU, SM, CUDA, driver, TensorRT and ORT versions),
  so a driver or TensorRT upgrade re-probes. A host with no CUDA device never writes a file. `NO_ALBUMENTATIONS_UPDATE`
  is set so albumentations does not make a network check at import. 10 tests in `app/tests/test_capability_memo.py`.
* **Audit result, no change needed:** every session in Stages 0-3 is created through the TensorRT session builder
  with TensorRT first, then CUDA, then CPU; in the baseline and in every run here no model fell to CPU and no engine
  was rebuilt. Engine and timing caches are keyed by the cache namespace plus model and precision, and dynamic shape
  profiles (min/opt/max) are explicit in `roop/trt_shape_profile.py`. The brief's keying
  `(model, gpu, precision, profile_shapes)` is already finer than needed.
* **Stage 0 keyframed identity vectors:** Stage 0 takes under 0.01 s on this job (no identity recipe). Resolving a
  keyframe track for 50,000 frames costs 1.1-1.8 s in total (`KeyframeTrack.vectors`, 21-35 us per frame, measured
  while another render was running). That is under 0.1% of a 50k render, so vectorizing it is not worth a change. The per-face part
  (dials, de-identification) depends on the target face on the swap path, which is Stage 3.
* **Open, not done:** about 4.3 s of Stage 1 is the FaceAnalysis pool being torn down and rebuilt (analyser builds
  #3 and #4 in the log) because `core.release_resources()` at job start releases it deliberately. Narrowing the
  pool in place was tried and abandoned: the rebuild is requested through that release path, not through
  `_ensure_face_analyser`, so the narrowing code was never consulted; it was reverted rather than shipped.
  The call site is `roop/core.py:629 release_resources()` -> `face_util.release_face_analyser()`.

### Task 2 - Stage 1 (no code change)

The premise (CPU decode, per-frame full-resolution detection) is false. Stage 1 is the sequential NVDEC scan
(`roop/video_io_hw.py` `NvZeroCopyReader`) plus sparse detection (`roop/sparse_range_scan.py`): 7.5 s for 3,000
frames (406 fps); its own scan is about 2.3 s of that and the rest is the pool rebuild above. Detector input
resolution is unchanged, as the guardrails require. Batched detection was not added: the detector workers are
idle most of Stage 1 (34% busy in the baseline), so batching would not move its wall time, and scene cuts and
active ranges feed Stage 2, whose output is now proven identical.

### Task 3 - Stage 2 (no code change)

* Stage 2 is bound by its two detector workers (about 90% busy; the VRAM governor holds the pool at 2, and a pool of
  3 was tried and is slower). The consumer thread that holds the Python loops holds the GIL for only 6.5 s of the
  42 s (`py-spy --gil`, 3,000 frames: tracker assign 1.3 s, scene histogram 0.7 s, flow anchor 0.4 s), about 2 ms
  per frame, a ceiling near 460 fps. Vectorizing those loops cannot show up in a Stage 2 that runs at 70 fps.
* The 20,000-frame run (frames 0-19,999, one process) slows from about 124 fps to about 33 fps over the clip, which
  is the content, not accumulated state: the same frames 12,000-14,999 run alone at 50 fps, against about 42 fps
  inside the long run. A smaller residual (roughly 16%) may be accumulation. Process RSS grew from 2.0 GB to 11.1 GB
  in the first 170 s and to 11.7 GB by 338 s.
  **A full 55,961-frame Stage 2 was still not measured**; the 50k projection in the baseline stays unverified.
* The checkpoint (`roop/stage_cache.py`) is already an uncompressed columnar `.npz` with a separate `.npy`
  trajectory, written atomically; writing 181.6 MB takes about 0.9 s per 3,000 frames. An asynchronous write would hide
  about 15 s at 50k (0.5%) at the cost of a resume-safety window, and was not built.

## 5. What this means for the 30-minute target

Phase 2 saves a fixed 11 s per process start plus about 2 s of Stage 2 per 3,000 frames. For a multi-GPU
`distributed_render.py` run that spawns one `run.py` per chunk, the 11 s is paid per chunk. The remaining budget
is Stage 3 (107 s of 205 s on this slice, 27.6 fps with the GPU 35% busy) and Stage 2 (about 70 fps on this slice,
33-50 fps on later content).

## 6. Reproducing

`benchmarks/tools/make_slice_project.py` (slice project with a fresh id), `render_marks.py` (stage windows from a
render log), `parity_stage2.py` (hand-off comparison). Launch: `python run.py --project <slice>.roop --render`.
The renders are written to `app/output/` (the headless runner ignores the project's `render.directory`).
