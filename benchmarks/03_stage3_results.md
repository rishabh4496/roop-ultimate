# Phase 3 results: Stage 3 (Render)

Branch `perf/pipeline-optimization`. Earlier reports: `benchmarks/01_baseline_audit.md` and `benchmarks/02_stage1_2_results.md`.

**Workload.** The user's clip, frames 0-2999, run headless with `run.py --project <slice>.roop --render` on an RTX 4070 (12,282 MiB).
- Every run uses a fresh project id, so the Stage 1/2 cache never short-circuits a run.
- `ROOP_STAB_CHUNK_MB=1513` is pinned. That reproduces the baseline's stabiliser geometry, "10 workers, 20 blocks x 24f per chunk", in every run (checked in every log).
- Nothing else ran on the GPU or CPU during a timed render.

**Models and settings are unchanged.** That covers models, restorers, stabilisation, precision, and the NVENC codec, CQ and colour settings. Every change below is bit-identical at the function level.

## 1. Verdict

Stage 3 is not bound by the GPU or by the encoder.
- During Stage 3 the GPU is ~33% busy (SM), NVENC 3% and NVDEC 2-3%.
- The CPU as a whole is ~20% busy.
- The ten Stage 3 worker threads are serialised on Python's interpreter lock (GIL). py-spy with `--gil` shows the lock held ~88% of Stage 3 wall time, and that is a lower bound.

So the levers that pay are the ones that take work *off the GIL*. Faster kernels, IO binding or deeper GPU queues do not pay here.

What was shipped:
- Six bit-identical replacements of GIL-holding NumPy idioms on the per-face path.
- A wider queue in front of the face parser, so it matches the parser's two-session pool.
- New per-substage profiler rows.

**Result in a counterbalanced A/F/F/A run (same session, same tree apart from the swapped files):**

| | Stage 3 run 1 / run 2 | Stage 3 mean | Stage 3 fps | Whole job run 1 / run 2 | Whole job mean |
|---|---|---|---|---|---|
| A: HEAD + profiler rows only | 103.46 / 106.55 s | 105.0 s | 28.6 | 201.85 / 203.29 s | 202.6 s |
| F: this phase | 99.62 / 92.63 s | **96.1 s** | **31.2** | 196.62 / 187.99 s | **192.3 s** |
| Delta | | **-8.9 s (-8.5%)** | +9% | | **-10.3 s (-5.1%)** |

**Noise.** Same-arm spread is 3.0% for A and 7.5% for F.
- An earlier A/B/C/C/B/A run in the same session gave A 100.86 / 102.22 s and C 95.90 / 100.93 s.
- C is everything in F except the last two reductions.
- Session-matched, the gain is -3.1% (C vs A in the A/B/C/C/B/A run) and -8.5% (F vs A here). Pooled over the four A runs and the four C/F runs it is -5.8% (103.3 s vs 97.3 s). **Read it as "about -6%, real but modest", not as a precise figure.**

**Quality gates** (§4). Output is indistinguishable from the baseline: it sits at the same floor where two runs of *unchanged* code differ from each other.
- SSIM 0.9972 against a null of 0.9972.
- PSNR 53.7-53.8 dB against a null of 53.8 dB.
- ArcFace drift 0.0029 mean against a null of 0.0028-0.0029.
- Frame count is 3,000 = 3,000, and codec, pix_fmt and colour tags are identical.

**The brief's 55 dB PSNR gate for I/O changes cannot be met by any build.** Two renders of HEAD itself sit at 53.8 dB.

**50,000 frames on one 4070: ~41 min (scenario A), down from ~44 min after Phase 2.** The 30-minute target is still not reachable on a single GPU (§7).

## 2. Task 1: where Stage 3's time goes

`ROOP_PROFILE=1`, the same slice. Rows are wall time summed over the 10 worker threads, so they overlap and add up to more than Stage 3's wall time.

New rows added this phase:
- `wait_reorder`: the in-order writer waiting for the next chunk.
- `wait_work`: a worker waiting for work.
- `mask_parse` / `wait_parse`: the face-parser network, and a worker waiting in the parser queue.
- `enhance_bypass`: the restorer's small-face shortcut. It used to be invisible.

| Row | prof1 (B tree: 4 reductions) total / ms per call | profC (C tree: + parser width) total / ms per call | Note |
|---|---|---|---|
| frame_total | 772.2 s / 257.4 | 716.0 s / 238.7 | sum over 10 workers |
| mask (RealityUX + occluder; 2 per face) | 309.5 s / 54.7 | 278.5 s / 49.2 | largest row |
| stabilize (temporal smoothers) | 157.1 s / 9.3 | 149.2 s / 8.8 | |
| swap (incl. cross-frame batcher wait) | 102.6 s / 45.4 | 102.9 s / 45.6 | only 22 s of it is GPU inference (§5) |
| wait_reorder (writer starved) | 97.1 s | 91.1 s | the encoder idles waiting for workers |
| face_matte | 97.0 s / 17.2 | 94.2 s / 16.7 | |
| blend / paste | 86.1 s / 30.5 | 81.1 s / 28.7 | |
| wait_parse | **85.5 s / 30.2** | **57.1 s / 20.2** | queue for the face parser: **-33%** |
| mask_parse (BiSeNet run) | 70.5 s / 24.9 | 73.2 s / 25.9 | |
| lighting | 42.9 s / 8.4 | 40.9 s / 8.0 | |
| enhance_bypass | 39.1 s / 17.3 | 36.4 s / 16.1 | see below |
| wait_work | 32.7 s | 32.3 s | |
| alignment | 7.5 s / 2.6 | 7.1 s / 2.5 | |
| decode (per frame) | 7.4 s / 2.47 | 6.1 s / 2.04 | NVDEC decode is not a limit |
| encode pipe write (per frame) | 5.1 s / 1.71 | 4.9 s / 1.64 | not a limit |
| Stage 3 wall | 103.45 s | 96.95 s | single runs |
| SM mean / p90; VRAM peak | 33.4% / 43%; 8,036 MiB | 31.6% / 41%; 8,038 MiB | |

**The brief's H2D, D2H and "swapper inference" rows.** These have no separate time on this pipeline.
- The swapper, parser and occluder run through ONNX Runtime with host arrays in and out.
- The copies sit inside the `session.run` call, which releases the GIL.
- The batcher's own counter puts all swap inference, copies included, at **22.0 s of GPU time in a 100 s Stage 3** (9.7 ms per face).

**Top 3 bottlenecks, measured before any hot path was edited:**

1. **GIL serialisation of the per-face CPU work.**
   - py-spy `--gil --threads` on the Stage 3 workers: the GIL is held ~88% of wall time. It under-counts: in a calibration, 4 pure-Python threads for 8 s read only 4.9 s.
   - The profile is flat: no single function dominates. GIL time is charged inclusively to:

     | Function | GIL share |
     |---|---|
     | process_mask | 16% |
     | apply_merger_post | 11% |
     | identity-distance calls | ~10% |
     | temporal stabilise | 10% |
     | face_matte | 9.6% |
     | paste_upscale | 8.3% |

   - This contradicts the "GPU-bound" framing of Stage 3. The GPU is two-thirds idle and so is the CPU.
2. **The face parser queue was 1 wide.**
   - RealityUX sent every BiSeNet parse through one shared `ThreadPoolExecutor(max_workers=1)`.
   - The parser's session pool is 2 wide (`ROOP_DETMASK_POOL=2`).
   - Each face waited 30.2 ms in that queue for a 24.9 ms network run.
3. **Mask / matte / blend CPU work.** `mask` + `face_matte` + `blend` = 493 s of the 772 s per-worker total. Most of it is NumPy and OpenCV on 512 px crops.

**Restorer finding (corrects `01_baseline_audit.md`).** The baseline report says Restore Ultra (RestoreFormer++) ran on Stage 3 faces. **It ran on none.**
- The user's config has `auto_bypass_restorer_native_swap: true`.
- With that on, faces of 320 px or less get `apply_dog_unsharp_mask` instead of the network. That is every face in this clip.
- This is a user setting, so it is preserved. Its cost is now visible as `enhance_bypass`: 16-17 ms per face, all CPU.

**The two mask calls per face are not redundant.** One comes from `mask_realityux` and the other from `mask_occluder`, which are two different processors.

## 3. What changed

All changes are on the per-face CPU path. Each one is pinned bit-for-bit to the code it replaced, by `app/tests/test_stage3_gil_reductions.py`. That test file keeps a verbatim copy of each old expression and compares on random, edge-case and fall-back inputs, using `np.array_equal`, bit views for floats.

| Change | Site | Why | Micro-cost (one thread, 512 px; GIL = interpreter time taken from a spinning thread) |
|---|---|---|---|
| Cosine distance without `np.linalg.norm` | `roop/utilities.py compute_cosine_distance` | `norm` holds the GIL for its Python-level dispatch; called many times per face | identical floats |
| Identity distance memoised per call | `ProcessMgr._id_dist` (`_dist_to_source`, `_dist_to_any_person`, selection loop) | the same (track, face, embedding, frame) distance was recomputed up to 3x per face | |
| Parser class masks via a 256-entry LUT | `Mask_RealityUX._in_classes` (replaces `np.isin`) | `np.isin` sorts and holds the GIL | |
| Read-only cached sampling grid | `temporal_smoother._sampling_grid` | a fresh `np.meshgrid` per warp | |
| Histogram match via `cv2.calcHist` + `cv2.LUT` | `procmgr_merger._hist_match_lut` | `np.bincount` + fancy-index gather held the GIL | wall 5.0 -> 0.75 ms, GIL 4.3 -> 0.84 ms per face |
| Bilateral range term via `cv2.absdiff` / `cv2.add` | `temporal_smoother._mean_abs_diff_channels` | `np.mean(axis=2)` held the GIL; NumPy sums the 3 channels as `((d0+d1)+d2)/3` in float32, and the cv2 order is the same, so the result is bit-identical | wall 2.7 -> 2.2 ms, GIL 0.65 -> 0.25 ms per call (2 calls per face) |
| Parser queue as wide as the parser pool | `Mask_RealityUX._parser_width` / `Initialize` | measured 30.2 ms queue wait per face for a 24.9 ms run | `wait_parse` -33% (85.5 -> 57.1 s); no new sessions, VRAM unchanged |
| Profiler rows | `ProcessMgr` (`wait_reorder`, `wait_work`, `enhance_bypass`), `Mask_RealityUX` (`mask_parse`, `wait_parse`); `terminal_dashboard` counts waits as idle and the bypass as restore time | Task 1 | |

**Micro-cost method.** `benchmarks/tools/gil_cost.py` measures under contention and is noisy, roughly ±0.5 ms. The table shows the second of two runs; the first run's readings were within noise and partly negative. The bit-identity is exact either way.

**The parser-queue change alone has no measurable effect on fps.**
- In the A/B/C/C/B/A run, B (4 reductions) was 97.15 s and C (+ parser width) 98.42 s, which is inside the noise.
- The wait it removes is real (`wait_parse` -33%), but the time moves to other GIL-bound work. That is what a GIL-bound render predicts.
- It is kept because it takes nothing away: there are no new sessions, the output is identical, and each face's latency drops.

**Ruled out this session.** `sys.setswitchinterval`, A/B'd earlier in this session, had no effect.

## 4. Quality gates

Tool: `benchmarks/tools/quality_gate.py`. It runs FFmpeg `ssim` + `psnr` per frame, and ffprobe `-count_frames` for codec, pix_fmt, colour space / range / transfer / primaries, size, rate and decoded frame count.

Identity: `benchmarks/tools/identity_drift.py`. It uses buffalo_l ArcFace on 220 sampled frames, pairs faces by IoU, and reports drift = 1 - cosine. Every comparison has a null control.

| Comparison | SSIM mean / min | PSNR avg / min | Identical frames | Frames < 35 dB | ArcFace drift mean / p95 / max | Frames | Metadata |
|---|---|---|---|---|---|---|---|
| **Null: A run 1 vs A run 2 (unchanged code)** | 0.99725 / 0.99467 | 53.79 / 50.53 dB | 767 | 0 | 0.00276 / 0.00493 / 0.00724 | 3000 = 3000 | identical |
| Null: A run 1 vs baseline_out.mp4 | 0.99722 / 0.99461 | 53.75 / 50.51 dB | 753 | 0 | 0.00291 / 0.00491 / 0.01438 | 3000 = 3000 | identical |
| **F run 1 vs baseline_out.mp4** | 0.99720 / 0.99462 | 53.70 / 50.51 dB | 751 | 0 | 0.00293 / 0.00502 / 0.00760 | 3000 = 3000 | identical |
| **F run 2 vs baseline_out.mp4** | 0.99728 / 0.99466 | 53.83 / 50.51 dB | 838 | 0 | 0.00297 / 0.00508 / 0.01507 | 3000 = 3000 | identical |
| F run 1 vs A run 1 | 0.99730 / 0.99464 | 53.86 / 50.51 dB | 797 | 0 | | 3000 = 3000 | identical |
| Null: F run 1 vs F run 2 | 0.99720 / 0.99461 | 53.71 / 50.53 dB | 751 | 0 | | 3000 = 3000 | identical |

**Metadata, every file:** hevc, 1280x720, yuv420p, tv range, bt709 / bt709 / bt709, 30/1, 3,000 decoded frames.

**Brief gates:**

- **SSIM >= 0.995: pass.** Every frame is at least 0.9946 and every mean is at least 0.9972, in all comparisons including the nulls.
- **Frame count and frame order: pass.**
  - The frame counts match exactly.
  - No frame falls below 50.5 dB. A frame written out of order or dropped would show up as a handful of frames collapsing to the 20-30 dB range.
  - The worst frames are the same indices (2903-2927) in every comparison, null included.
- **ArcFace drift <= 0.005: pass, read against the null.**
  - Mean drift is 0.0029-0.0030 for F, against 0.0028-0.0029 for unchanged code.
  - p95 is about 0.005 in *every* comparison, null included.
  - So the run-to-run spread of the pipeline already sits at the gate.
- **PSNR >= 55 dB (I/O / warp-only changes): cannot be met by any build.** Unchanged code against itself scores 53.79 dB.
  - The renders are not bit-reproducible: the GPU's reduction order varies from run to run, and the temporal stabiliser carries that difference forward.
  - F is at the same floor (53.70-53.86 dB), so it is indistinguishable from unchanged code.
  - **Gate proposal:** "within 0.3 dB of the same-session null control". Not applied here without your OK.
- **PSNR >= 42 dB (FP16 / TRT changes): not applicable.** No precision, engine or model changed. For reference, all F results are over 53 dB.

## 5. Tasks 2-4: measured, not built

Each item was checked against a named site and a measurement before deciding.

**Zero-copy OrtValue IO binding (Task 2).** Not built.
- The copies it would remove run inside `session.run`, which releases the GIL. They are not on the serialised path.
- The GPU is 67% idle.
- All swap inference, copies included, is 22.0 s of GPU time over 2,261 faces (9.7 ms per face) in a 100 s Stage 3, while the workers are waiting on the GIL.
- Earlier measurements on this code base agree: pinning saved 0.06-0.33 ms per frame, and a TensorRT CUDA graph saved at most 0.5 ms per call (memory notes, Stage 13 / VRAM-resident briefs).

**FP16 vs FP32.** No precision changed. The GPEN/RF++ mixed-precision decisions from 12-05/12-06 stand.

**Zero-face bypass.** Already exists and is proven by `app/tests/test_stage13_noface_passthrough.py`.
- Frames with no plan entry skip the detector, swapper, mask and enhancer, through the `_temporal_faces` cache in `ProcessMgr.swap_faces`.
- On this clip, frames 0-~700 have no target and render at ~119 fps.

**Decoupled stages with bounded queues (Task 3).** Already exists.
- Stage 3 is decode thread -> bounded work queue -> 10 workers -> ordered writer queue -> NVENC pipe.
- The new rows show that the bounds are not the limit:
  - Workers wait for work only 32 s out of ~1,000 worker-seconds.
  - The writer waits 91-97 s for the *next* frame, so the encoder is starved, not blocking.
- A deeper queue would only buffer more frames waiting for the GIL.

**VRAM-aware cross-frame batching (Task 3).** Already exists.
- The swap batcher is `roop/swap_batcher.py`, enabled with `ROOP_BATCH_SWAP_XFRAME`.
- It is governed by `roop/vram_governor.py` (`governed_batch_cap`, `runtime_step_down`; tests `app/tests/test_vram_governor.py`, `test_stage14_trt_vram_queues.py`).
- Measured: 1,463 batches for 2,261 faces. Average batch 1.55, maximum 7, and 57% of batches have a single face.
- Batches are small because faces arrive no faster than GIL-bound workers produce them. A bigger batch cap cannot coalesce faces that have not arrived yet.
- RF++ is a static batch-1 engine and is bypassed on this clip anyway.
- **VRAM peak:**

  | Runs | Peak | Share of 12,282 MiB |
  |---|---|---|
  | profiled runs | 8,036-8,038 MiB | 65% |
  | A runs | 8,411-8,526 MiB | 68-69% |
  | F runs | 8,305-8,309 MiB | 68% |

  All are under the 85% cap with no step-down needed. No shared-memory spill and no OOM occurred.

**GPU warp/blend and NV12 encode pipe (Task 4).** Not built. Its own precondition, measured CPU/GIL contention in those ops, is not met.
- The OpenCV warps and blends release the GIL: they cost 0.01-0.2 ms of GIL per call in the idiom bench.
- Moving them to the GPU would not shorten the serialised part.
- An earlier measurement found a GPU warp 3-4x *slower* than cv2 with host-resident frames, because of the extra copies.
- The encode pipe write is 1.6-1.7 ms per frame and the writer is starved (above), so it is not a bottleneck.
- An NV12 pipe would move the RGB->YUV conversion out of ffmpeg's swscale. That changes pixels, which is a colour-accuracy risk for no measured gain.

## 6. GPU / encoder utilisation during Stage 3 (nvidia-smi dmon, 1 s)

| Run | Stage 3 s | SM mean / p90 | NVENC mean | NVDEC mean | VRAM peak |
|---|---|---|---|---|---|
| A run 1 | 103.46 | 32.9% / 42% | 3.1% | 2.8% | 8,526 MiB (69%) |
| F run 1 | 99.62 | 31.4% / 43% | 3.1% | 2.9% | 8,305 MiB (68%) |
| F run 2 | 92.63 | 32.6% / 44% | 3.4% | 3.3% | 8,309 MiB (68%) |
| A run 2 | 106.55 | 33.0% / 40% | 2.7% | 2.5% | 8,411 MiB (68%) |

SM% barely moves. The GPU waits on the same GIL-bound producer before and after.

## 7. Updated 50,000-frame projection (one RTX 4070)

Method: per-frame costs from the slice, scaled linearly as in `01_baseline_audit.md` §5.
- Stage 1: 2.46 ms per frame.
- Stage 2: 13.9 ms per frame (Phase 2: 41.65 s / 3,000).
- Stage 3: 32.0 ms per frame (F mean) versus 35.8 ms (Phase 2 final). Scenario B scales Stage 3 by the baseline's 43.7/36.2 for target-on-every-frame.
- Fixed costs: startup 40.4 s, teardown 2.5 s, Stage 4 ~10 s.

| Scenario | S1 | S2 | S3 | Fixed + S4 | **Total** | fps | vs 1,800 s |
|---|---|---|---|---|---|---|---|
| A, after Phase 2 | 123 s | 694 s | 1,790 s | ~53 s | 2,660 s (44.3 min) | 18.8 | 1.48x short |
| **A, after Phase 3** | 123 s | 694 s | **1,601 s** | ~53 s | **2,471 s (41.2 min)** | **20.2** | **1.37x short** |
| B, after Phase 3 (target on every frame) | 123 s | 694 s | 1,933 s | ~53 s | 2,803 s (46.7 min) | 17.8 | 1.56x short |

**Caveats.**
- The full-length (55,961-frame) Stage 2 rate is still unmeasured. The 21-30 fps seen in an uncontrolled UI run (`01` scenario C) would add 1,000-1,700 s.
- **Single GPU, 30 minutes is still not reachable.** The remaining Stage 3 lever is the GIL itself: running the per-face work in processes instead of threads, or moving the mask/matte/blend chain into one native call. Either is an architectural change and is for Prompt 4 to decide.

## 8. Reproduce

- **Runs.** A slice project from `app/projects/<id>.roop`, frames 0-2999, a fresh project id per run, `ROOP_STAB_CHUNK_MB=1513`, with nvidia-smi `dmon -s um -d 1` alongside. Add `ROOP_PROFILE=1` for the substage table.
- **Per-stage marks:** `benchmarks/tools/render_marks.py <run dir>`.
- **Stage 3 window GPU stats:** `benchmarks/tools/dmon_stage3.py <run dir>`.
- **GIL profile:** `py-spy record -r 50 -f speedscope --threads --gil -p <pid>`, summarised with `benchmarks/tools/gil_profile_summary.py prof.json stab_proc`.
- **GIL micro-cost of a callable:** `benchmarks/tools/gil_cost.py`.
- **Quality:**
  - `benchmarks/tools/quality_gate.py <cand.mp4> benchmarks/baseline_out.mp4 --json out.json`
  - `benchmarks/tools/identity_drift.py <cand.mp4> <ref.mp4>`
  - Always run each against a null pair as well.
