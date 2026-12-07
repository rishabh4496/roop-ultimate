# 01 — Pipeline baseline audit (toward 50,000 frames in 30 minutes)

Date: 2026-12-07 · Branch `perf/pipeline-optimization` (from `599e257`) · Machine: MAIN (RTX 4070 12 GB)
No production code was modified. Every number below marked **measured** comes from the two runs in this session (section 3).
Everything under "Proposed optimization" and "Expected impact" is a **hypothesis from reading code and telemetry**, not a measured result.

Target: 50,000 frames / 1,800 s = **27.78 fps end to end = 36.0 ms per frame, everything included.**

## 1. Environment (measured)

| Item | Value |
|---|---|
| OS | Windows 11 Pro 10.0.26300 |
| CPU | Intel Core i9-14900K, 24 cores (8 P + 16 E) / 32 threads; render workers pin to P-cores |
| RAM | 31.7 GB (about 19.5 GB free before the runs) |
| GPU | 1x RTX 4070, 12,282 MiB, cc 8.9, PCIe 4.0 x16, 200 W limit, WDDM, driver 621.40 (CUDA UMD 13.5) |
| Python | 3.10.20 (`app/env`) |
| ONNX Runtime | onnxruntime-gpu 1.23.2: `TensorrtExecutionProvider, CUDAExecutionProvider, CPUExecutionProvider` |
| PyTorch / CUDA / cuDNN | 2.7.0+cu128 / 12.8 / 9.7.1 |
| TensorRT | 10.9.0.34 (5 engines already cached in `models/trt_cache`, so no engine build in either run) |
| CuPy / OpenVINO | not installed |
| FFmpeg | 8.1.2, NVENC h264/hevc/av1, CUVID h264/hevc/av1/vp9/… |
| GPUs for multi-GPU | **one** — the multi-GPU numbers below are projections, not measurements |

## 2. Workload

| Item | Value |
|---|---|
| Clip | The user's own job of 2026-12-07: `app/temp/api_uploads/Exe0bw21psqmoriginal.mp4`, H.264 1280x720 30/1 CFR, 55,961 frames, AAC audio |
| Slice | **frames 0–2999 (exactly 3,000)**, set through the project's in/out points (the source file is not re-encoded) |
| Source | `app/facesets/ashna.fsz` (one source, no blend) |
| Project | a copy of `app/projects/4a6e3d52e08144a2.roop` (the user's project for this clip): only the id, in/out range and output name were changed |
| Settings | the project's own settings, unchanged: detection **Selected face** (1 target person, identity lock on), `hyperswap` (TensorRT mixed), **Restore Ultra** (RestoreFormer++, TensorRT, profile FAST), mask **RealityUX** (BiSeNet + occluder), retinaface_r50 640 px at threshold 0.60, temporal detection on, stabilizers face/landmarks/mask/enhancer/HF texture on, `hevc_nvenc` quality 14 preset p5, audio kept |
| Threads | project: `auto_thread_selection` (7); the runtime optimizer raised it to **10 workers** in both runs |
| Runner | `python run.py --project <slice>.roop --render` (headless `roop/project_render.py:127 render_project()`, the same loader and worker as the UI's Resume) |
| Content | Stage 2 verified the selected person on **2,264 / 3,000 frames (75.5%)**. Frames 0–~750 show other people but not the selected one, so Stage 3 swaps nothing there |

The output was verified: `benchmarks/baseline_out.mp4` is HEVC 1280x720, **3,000 video packets**, AAC audio, 100.0 s, 95.1 MB. Stage 4 reported `frames 3000 == expected 3000`, colour bt709/tv preserved, no problems.

Restore Ultra **did run**: its TensorRT session went active, and the enhancer stabiliser blended 2,730 enhanced crops for 2,828 swapped faces.

Swap rate: Stage 3 swapped **2,264 / 2,264** of the frames Stage 2 verified, and 2,828 faces, identical in both runs. The swap audit's "49.5% of detected faces not swapped" are other people, which Selected-face mode refuses (median refusal at 1.23x the match threshold).

## 3. Measured results — two identical runs (null control)

| Stage | Run 1 | Run 2 | Δ | Per frame (mean) | fps (mean) |
|---|---|---|---|---|---|
| Startup (launch → Stage 0) | 52.62 s | 50.03 s | 5% | — | — |
| Stage 0 — source identity | <0.01 s | <0.01 s | — | ~0 | — |
| Stage 1 — sparse pre-scan | 7.37 s | 7.41 s | 0.5% | 2.46 ms | 406 |
| Stage 2 — tracking pre-pass | 43.43 s | 43.35 s | 0.2% | 14.46 ms | 69.1 |
| Stage 3 — render (whole slice) | 109.67 s | 107.80 s | 1.7% | 36.2 ms | 27.6 |
| ↳ Stage 3, frames 0–700 (no target) | 5.8 s | 6.0 s | | 8.4 ms | 119 |
| ↳ Stage 3, frames 800–3000 (target on every frame) | 96.8 s | 95.4 s | 1.5% | **43.7 ms** | **22.9** |
| Stage 4 — verify + audio remux | 0.56 s (mux 0.33) | 0.60 s (mux 0.25) | | 0.19 ms | — |
| Teardown (Stage 4 done → exit) | 6.6 s | 5.8 s | | | |
| **Job (Stage 0–4, app's report)** | 164.2 s | 162.3 s | 1.2% | 54.4 ms | **18.4** (report: 18.63 / 18.85 effective) |
| **Total, launch to exit** | **220.07 s** | **215.42 s** | 2.1% | 72.6 ms | **13.8** |

Noise between the two runs is **≤2%** on every stage. Effects of about 5% or less cannot be resolved with two arms.

### Telemetry per stage (run 1; `benchmarks/baseline_gpu.log` = `nvidia-smi dmon -s pucvmt -d 1`; CPU/RAM from a 1 s psutil sampler)

| Window | GPU SM busy, mean / p90 / max | Power (of 200 W) | NVDEC / NVENC | GPU memory used | CPU total, mean / hottest core | Process RSS max / free RAM min |
|---|---|---|---|---|---|---|
| Startup | 11% / 19% / 60% | 41 W | 0 / 0 | up to 6.0 GB | 16% / 57% | 9.3 GB / 10.3 GB |
| Stage 0+1 | 8% / 16% / 42% | 52 W | 13% / 0 | 6.2 GB | 40% / 67% | 10.3 GB / 9.5 GB |
| Stage 2 | **44% / 57% / 60%** | 103 W | 4% / 0 | 7.0 GB | 17% / **83%** | 10.7 GB / 8.8 GB |
| Stage 3, target present | **35% / 42% / 52%** | **66 W** | 0.3% / 2.4% | 8.6 GB (peak 7.25 GB app VRAM) | **20% / 77%** | **16.7 GB / 3.4 GB** |
| Stage 4 | 3% | 38 W | 0 / 0 | 5.6 GB | 18% / 71% | 10.1 GB / 10.0 GB |

Stage 3 per-op figures as the app reports them (`baseline_report.json` → `stages.STAGE_3_MAIN_SWAP.ops`, host wall time per call):
- model (TensorRT, swap + enhance): 44.9 ms per call, 2,256 calls
- blend (cv2, CPU): 31.1 ms per call, 2,828 calls
- warp (cv2, CPU): 2.6 ms per call
- decode (NVDEC): 2.1 ms per call
- encode (NVENC pipe): 1.6 ms per call

The live `[Telemetry]` lines give summed thread time per frame: mask 63–72 ms, other 51–61 ms, blend 25–30 ms, swap 18–22 ms, restore 1.1–1.4 ms, encode 1.4 ms. The app names **mask** as its top cost (38–40%). Per `AGENTS.md`, these figures are summed across workers and are not a speedup budget.

**What the telemetry shows (measured):** in Stage 3 the GPU had no kernel running about 65% of the time, drew a third of its power limit, and stayed at 2.1 GHz. The CPU averaged 20% with no core pinned. **Neither device is saturated.** The likely limit is serialization between the 10 workers: GPU guard locks, the GIL, and in-order chunk retirement. That is a **hypothesis**: no lock-wait or GIL profile was taken in this phase. It contradicts the standing "the pipeline is GPU-bound" frame in `AGENTS.md`, at least for this config (Restore Ultra + RealityUX + Selected face at 720p).

Unexplained, not chased in this phase:
- The report counts `neural_inferences` 1,693 over "1,701 faces" while `faces_swapped` is 2,828.
- Of the swapped faces, 1,127 are gap-filled.
- TemporalSmartSkip marked 36 near-static faces `REUSE_FLOW_WARP` (8 faces, 0.5%, skipped swap and enhance) by default. This conflicts with the brief's rule against skipping enhancement on face frames, and it is the user's call, not a perf change.

### Earlier evidence that this 3,000-frame slice may under-state Stage 2 at full length (not measured in a controlled run)

The user's own render of the **whole** 55,961-frame clip ran earlier today in the UI and stopped mid-Stage 2. Its dashboard read Stage 2 at 70% after about 22 minutes (≈30 fps average), with an ETA implying about 21 fps at that point, against **69 fps** on this slice. That run was not controlled (UI open, 8.8 GB free RAM at start). A 12-06 memory note also records unexplained Stage 2 RAM growth of about 51 KB per frame. **The full-length Stage 2 rate must be measured before any 50k projection is trusted.**

## 4. Stage table

| Stage | Exact file & function | Measured time / fps | Observed bottleneck (CPU/GPU/VRAM/I/O) | Proposed quality-preserving optimization | Expected impact (hypothesis) | Quality risk |
|---|---|---|---|---|---|---|
| Startup | `run.py` → `app/run.py`; `roop/project_render.py:127 render_project()`; `roop/startup_state_machine` MODEL_RUNTIME_INIT; `roop/ProcessMgr.py:1045 initialize()` → `:1423 p.Initialize()`; `roop/trt_session_builder.py:560 build_trt_session()` | 50.0–52.6 s + 5.8–6.6 s teardown (one-off) | Serial model and session loading: GPU 11%, CPU 16%, no device busy | Single GPU: none needed (3% of the 30 min budget). **Multi-GPU: one persistent worker per GPU that renders consecutive chunks**, instead of `distributed_render.py` spawning a new `run.py` per chunk | Single GPU ≤57 s. Multi-GPU with the default 10 s chunks: removes ~57 s per chunk, which otherwise dominates (see §5) | None (same models and engines) |
| Stage 0 | `roop/procmgr_batch.py:837` → `roop/stage0_preflight.py:249 freeze_for()` | <0.01 s | — (V1 faceset, nothing to pre-apply) | None | 0 | — |
| Stage 1 | `procmgr_batch.py:873-944` → `roop/sparse_range_scan.py:554 scan_active_ranges()` (sequential NVDEC `roop/video_io_hw.py:390 NvZeroCopyReader`) | 7.4 s, 406 fps (2.46 ms/f) | Light: NVDEC 13%, 2 workers at 34% use; found 0% face-free frames on this slice | Run it concurrently with model init, or skip it when Stage 2 densely scans every frame anyway (`detect_interval=1`) | ≤123 s on 50k (~4% of total) | Low, but Stage 1 also supplies scene cuts and ranges to Stage 2, so prove they are identical (hash Stage 2's output) |
| Stage 2 | `procmgr_batch.py:986-1041` → `roop/procmgr_tracking.py:2620 _precompute_temporal()`, `:3137 _build_temporal_faces()`, `:2820 _seal_trajectory()`; `roop/stage2_plan.py:57 build_stage2_plan()` | 43.4 s, 69.1 fps (14.46 ms/f); 3,000 detector calls, 0 flow-tracked | GPU 44% (p90 57%), one hot CPU core at 83% (single consumer thread; the 12-07 note found flow anchor + histogram), ffmpeg decode 23% CPU, H2D 1.5 GB/s | (a) **First measure Stage 2 on the full 55,961-frame clip** (slice 69 fps vs ~21–30 fps seen at full length). (b) **Pipeline Stage 2 into Stage 3**: S3 consumes block N while S2 tracks block N+k, so S2 leaves the critical path if S3 is slower | (a) unknown, possibly >1,000 s on 50k. (b) up to −723 s on 50k (−26%) if fully overlapped | (a) none. (b) **Medium**: gap-fill looks ahead ≤10 f and identity lock / trajectory sealing use whole-clip information. Needs a lookahead window and a hash comparison of the per-frame face rows (`tests/surface_snapshot.py`) |
| Stage 3 — scheduling | `procmgr_batch.py:1098-1210`; `roop/ProcessMgr.py:2385 _run_stab_parallel()` (`:2600 _reader`, `:2818 _stab_worker`, `:2721 _writer`); BatchSwap max_batch 7 | 107.8–109.7 s, 27.6 fps; **22.9 fps (43.7 ms/f) when the target is present** | **Neither GPU (35% SM, 66 W) nor CPU (20%) saturated**; input queue empty 12%; RSS 16.7 GB, free RAM 3.4 GB | Profile before building: `py-spy --gil` dump plus lock-wait counters on `_gpu_guard` and in-order retirement, to find what serializes 10 workers | Measurement only. Theoretical ceiling if S3 became GPU-bound: ~2.5x (35% → ~90% SM); that is an upper bound, not a forecast | None |
| Stage 3 — swapper | `ProcessMgr.py:6406-6490` (`_swap_batcher` / `RunBatchMulti`), `roop/processors/FaceSwapInsightFace.py` (hyperswap, TRT mixed) | swap ~18–22 ms/frame summed thread time | GPU share of the 44.9 ms "model" call; not saturated | Keep precision (`PRECISION_POLICY.md`). Only scheduling changes (larger cross-frame batches once the lock is found) | Unknown | None if bit-exact per sample; TRT batch size can change kernels, so check against the 0.71/255 noise floor |
| Stage 3 — enhancer | `ProcessMgr.py:6832-6843 p.Run()`, `:6877 _restore_ultra_recombine()`, `:5620 _stabilize_enhanced()`; `roop/processors/Enhance_RestoreUltra.py` | inside "model" 44.9 ms/call; restore post-step 1.1–1.4 ms/frame | GPU, not saturated | Batch enhancer calls across faces/frames the way BatchSwap batches the swapper (no precision change) | Unknown | Low if bit-exact per sample |
| Stage 3 — masks / occlusion / matte | `roop/procmgr_masking.py:1305 process_mask()`, `:1768 _composite_mask()`; `ProcessMgr.py:5634 _face_matte_for()`; `roop/processors/Mask_RealityUX.py` | **mask 63–72 ms/frame summed thread time, the app's #1 cost (38–40%)** | Mix of GPU parser/occluder calls and CPU morphology/feather | Batch the BiSeNet parser + occluder across frames; move the CPU morphology/feather to GPU (`tools/bench_mask_gpu_morphology.py` exists) | Unknown; this is the largest named cost | Medium: GPU morphology is not bit-identical to cv2. Gate on the noise floor and run the identity-based perf regression |
| Stage 3 — paste / blend | `procmgr_masking.py:629 paste_upscale()` (called at `ProcessMgr.py:7415/7417`) | **blend 31.1 ms/call, cv2 CPU**; warp 2.6 ms/call | CPU, single-threaded cv2 per worker (OpenCV threads = 1) | Wire the existing fused post-process Triton kernel (10-22 note: 7–20x faster in isolation, never wired; brush sign must be paint=KEEP) | Unknown end to end. Note the earlier measured negative: GPU warps with host frames were 3–4x SLOWER (10-25) | Medium: numeric differences; same gates |
| Stage 3 — mouth custody / lip-sync | `ProcessMgr.py:7444 mouth_custody.fallback_for()`, `procmgr_masking.py:2083 apply_mouth_area()` | not active (`restore_original_mouth` off, lip-sync off) | — | None | 0 | — |
| Stage 3 — decode / encode | `roop/nvdec_reader.py:199 FFmpegVideoReader` / `video_io_hw.py`; `roop/ffmpeg_writer.py:109 FFMPEG_VideoWriter` (hevc_nvenc p5, q14) | decode 2.1 ms/call, encode 1.6 ms/call; NVENC 2.4% | Not a bottleneck | None. Do not touch the encoder (rule 3) | 0 | — |
| Stage 4 — verify + audio | `roop/core.py:1947` → `roop/finalize_output.py:245 finalize_render()` | 0.56–0.60 s (mux 0.25–0.33 s) | — | None | ~0 | — |
| Stage 4 — multi-GPU | `roop/distributed_render.py:420 main()` (`--chunk-seconds`, default 10) → `:270 render_distributed()`: one `run.py` subprocess per GOP chunk, `CUDA_VISIBLE_DEVICES` per GPU, concat-copy + `restore_audio` | not measurable (1 GPU) | Per-chunk process start (~57 s) versus ~16 s of work in a 10 s / 300-frame chunk | Set `--chunk-seconds ≈ clip / N_GPUs`, or keep a persistent worker per GPU | See §5 | Each chunk starts with cold trackers and stabilizers, so larger chunks mean fewer seams. Seams need a visual check |

## 5. Feasibility: projecting 50,000 frames from the measured baseline

Measured per-frame costs (mean of the two runs):
- Stage 1: 2.46 ms
- Stage 2: 14.46 ms
- Stage 3: 36.2 ms at this slice's mix (75.5% target frames), or 43.7 ms with the target on every frame
- Stage 4: ~0.2 ms
- Fixed cost: ~57.5 s (startup plus teardown)

Projected 50,000-frame wall clock on one RTX 4070:

| Scenario | S1 | S2 | S3 | Fixed + S4 | **Total** | **fps** | vs 1,800 s |
|---|---|---|---|---|---|---|---|
| A: same content mix as the slice, linear scaling | 123 s | 723 s | 1,812 s | ~67 s | **2,725 s (45.4 min)** | 18.3 | **1.51x short** |
| B: target present on every frame | 123 s | 723 s | 2,183 s | ~67 s | **3,096 s (51.6 min)** | 16.2 | **1.72x short** |
| C: A, but Stage 2 at the ~21–30 fps seen on the full clip (uncontrolled) | 123 s | 1,670–2,380 s | 1,812 s | ~67 s | 3,670–4,380 s (61–73 min) | 11.4–13.6 | 2.0–2.4x short |

**Single GPU: 30 minutes is not reachable with the current architecture.**
- Stage 3 alone (36.2–43.7 ms per frame) already meets or exceeds the whole 36.0 ms budget.
- Stage 2 runs before it, not alongside it, adding 14.5 ms.
- Reaching 30 minutes would need Stage 2 fully off the critical path (pipelined into Stage 3) **and** Stage 3 faster. With Stage 2 hidden, 1,800 − 123 − 67 = 1,610 s are left for Stage 3, which is 32.2 ms per frame: **1.12x** faster than now in scenario A, **1.36x** in B.
- The idle GPU in Stage 3 (65% idle) suggests headroom may exist, but that is unproven until the serialization is profiled.
- If scenario C holds at full length, Stage 2 must be fixed first.

**Multi-GPU (projection; only one GPU here, so unmeasured), each GPU a 4070-class card, chunks sized `--chunk-seconds = clip / N`:**
- **Per-frame cost per GPU:** S1 + S2 + S3 + S4 = 53.3 ms (scenario A) or 60.8 ms (B), plus ~57.5 s per worker and an assumed ~20 s for slice copy, concat and remux.
- **2 GPUs (25,000 frames each):** A ≈ 1,333 + 78 = **~1,410 s (23.5 min)**; B ≈ 1,520 + 78 = **~1,600 s (26.7 min)**. That meets the target with thin margin and assumes Stage 2 holds 69 fps at 25k frames, which scenario C questions.
- **3 GPUs:** A ≈ 890 + 78 ≈ **~970 s (16 min)**; B ≈ 1,013 + 78 ≈ **~1,090 s (18 min)**.
- **With the default `--chunk-seconds 10`:** each 300-frame chunk costs ~16–18 s of work plus ~57.5 s of process start, so a GPU delivers only about 4 fps and **about 7 GPUs** would be needed.
- **RAM constraint:** one render process peaked at **16.7 GB RSS** here with 3.4 GB left free on a 31.7 GB machine. Two workers in one 32 GB box would not fit as configured; multi-GPU means one GPU per ≥32 GB machine, or a smaller stabilizer chunk budget (`ROOP_STAB_CHUNK_MB`, which changes pixels, see `AGENTS.md`).

**Conclusion:** on this config and content, the measured single-GPU rate is **18.3 fps for the job (13.8 fps launch to exit) against 27.78 fps needed.**
- Single GPU needs a ~1.5–1.7x end-to-end gain, without cutting any quality, and most likely needs Stage 2 overlapped with Stage 3. It is not achievable as built.
- Multi-GPU at 2–3 GPUs with large chunks is the plausible route on paper, subject to measuring full-length Stage 2 and per-machine RAM.

## 6. Recommended first steps for Prompt 2 (measurement before any change)

1. Run Stage 2 controlled on the whole clip, or on a 50k slice with the app closed, logging RSS. This confirms or kills scenario C.
2. Profile Stage 3 with py-spy (GIL), lock-wait counters and `ROOP_PROFILE`, to name what serializes 10 workers while the GPU idles 65% of the time.
3. Only then pick between pipelining Stage 2 into Stage 3, mask/blend batching on the GPU, and persistent multi-GPU workers. Run each as a counterbalanced A/B on ≥600 frames, reading swap rate and faces/s beside fps.

## 7. Reproduction

```
# slice project (copies the user's project; only id / in-out / output name change)
app/env/Scripts/python.exe <scratch>/make_slice_project.py app/projects/4a6e3d52e08144a2.roop <scratch>/run1/perf_baseline_0_3000.roop 0 3000 <repo>/benchmarks baseline_out.mp4 perf_baseline_0_3000_r1
# render with telemetry (nvidia-smi dmon -s pucvmt -d 1 -o T, psutil 1 s sampler, timestamped stdout)
PYTHONUNBUFFERED=1 app/env/Scripts/python.exe run.py --project <scratch>/run1/perf_baseline_0_3000.roop --render
```

Artifacts (untracked, not committed):
- `benchmarks/baseline_out.mp4` — the app wrote it to `app/output/`, ignoring the project's render directory, and it was moved here.
- `benchmarks/baseline_gpu.log`
- `benchmarks/baseline_report.json` — run 1's `app/run_history.json` entry, including `report.stages`.
- The repeat run and both timestamped logs are in the session scratchpad.

Side effects on user data:
- Each run appended an entry to `app/run_history.json`.
- Each run wrote a checkpoint record for its `perf_baseline_0_3000_r{1,2}` project id under `app/projects/`.
