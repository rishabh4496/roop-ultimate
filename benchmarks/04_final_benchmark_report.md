# Phase 4: Stage 4 mux fast path, multi-GPU hardening, final benchmark

Branch `perf/pipeline-optimization`. Earlier reports: `01_baseline_audit.md`, `02_stage1_2_results.md`, `03_stage3_results.md`.
Date: 2026-12-08. Machine: MAIN (one RTX 4070 12 GB). Everything marked **measured** was measured in this session. Everything marked **projection** is arithmetic on measured numbers, never a run.

## 1. Verdict

- **Stage 4 already avoided re-encoding the video and the source's own audio.** This phase measured that at decode level and fixed four real defects around it:
  1. An untrimmed render of an AVI source started its audio 1.3 s late, and Stage 4 rejected the render.
  2. A source whose audio the MP4 cannot carry (WMV) failed Stage 4 outright.
  3. The synthetic-media label was a second remux *after* verification. It left a trimmed render's audio 5-21 ms past the last frame.
  4. A dub track was always re-encoded to AAC, even when it already was AAC.
  - The video packets are now byte-identical to the intermediate's in every case tested. Audio is 0 samples off at head and tail.
- **Multi-GPU: this host has one GPU, so there is no single-vs-multi benchmark.** The audit found four real defects in the distributed path; all are fixed and unit-tested:
  1. NVML ignores `CUDA_VISIBLE_DEVICES`, so a worker pinned to GPU 1 sized its VRAM budget from GPU 0. Fixed at 10 NVML call sites, plus 2 `nvidia-smi --id=` sites in `runtime_optimizer.py` found in review (the hardware profile's VRAM tier, pools, batches and fp32-vs-mixed choice came from GPU 0).
  2. Every chunk failed on Windows: the child's UTF-8 output was decoded with the ANSI code page.
  3. Every chunk render failed with "target media is no longer loaded": the chunk project lost its `target_media_id`.
  4. The joined deliverable carried no synthetic-media label.
  - Chunk count is now a multiple of the GPU count, concurrency is capped by available RAM, and a seam timeline check rejects duplicate or dropped frames.
  - **The distributed path has still not completed a real render.** The run after the fixes was stopped by Claude Code's low-memory guard during its first chunk, and was not restarted.
- **Final end-to-end run (measured):**
  - 193.8 s launch to exit for 3,000 frames, against the baseline's 217.9 s: **1.12x**, 15.5 fps against 13.8.
  - Output is indistinguishable from `baseline_out.mp4`: SSIM 0.99726, PSNR 53.80 dB, against a same-code null of 0.99720 / 53.69 dB.
  - Metadata identical, frame count exact, audio drift 0 samples, no memory growth.
- **50,000 frames on one 4070: ~41 min (scenario A) to ~47 min (target on every frame). The 30-minute target is not met on one GPU.** The limit is not the GPU (33% busy in Stage 3) but Stage 3's interpreter lock and Stage 2 running before Stage 3. Two GPUs reach ~22-25 min on paper, but only on a host with roughly 34 GB of RAM free for two render processes, which this 32 GB desktop does not have (§5).

## 2. Stage-by-stage, before vs after (measured)

Workload as in 01-03: the user's clip `app/temp/api_uploads/Exe0bw21psqmoriginal.mp4`, frames 0-2999, the user's project settings, headless `run.py --project <slice>.roop --render`, fresh project id per run, `ROOP_STAB_CHUNK_MB=1513` (the log shows `10 workers, 20 blocks x 24f per chunk` in every run). Stage windows: `benchmarks/tools/render_marks.py`.

| Stage | Baseline (01; mean of 2) | After Phase 3 (03; F mean) | **Final F2** (this phase) | F1 (perturbed, see note) | Final vs baseline |
|---|---|---|---|---|---|
| Startup (launch -> Stage 0) | 51.33 s | ~40.4 s | **41.28 s** | 44.40 s | -10.1 s |
| Stage 0 (source identity) | <0.01 s | <0.01 s | <0.01 s | <0.01 s | - |
| Stage 1 (sparse pre-scan) | 7.53 s (398 fps) | ~7.6 s | **7.38 s (406 fps)** | 9.87 s | noise |
| Stage 2 (tracking pre-pass) | 43.39 s (69.1 fps) | ~41.7 s | **42.04 s (71.4 fps)** | 43.58 s | -1.4 s |
| Stage 3 (render) | 107.84 s (27.8 fps) | 96.1 s (31.2 fps) | **95.68 s (31.4 fps)** | 101.96 s | **-12.2 s (1.13x)** |
| Stage 4 (verify + mux) | 1.73 s | - | **1.57 s** | 1.59 s | noise |
| Teardown (incl. the old label remux) | 2.75 s | - | **2.54 s** | 2.69 s | noise |
| **Total, launch to exit** | **217.89 s (13.8 fps)** | 192.3 s | **193.80 s (15.5 fps)** | 207.40 s | **-24.1 s, 1.12x** |
| Job only (Stage 0-4) | 163.8 s (18.3 fps) | - | 150.0 s (20.0 fps) | 160.3 s | 1.09x |

- **F1 is not a valid timing arm.** While it rendered I ran unit tests that encode video with FFmpeg on the same CPU, and free RAM fell to 1.8 GB mid-Stage 3. F2 ran on an idle machine and is the number to quote. F1 still counts for quality and memory, below.
- Phase 4 does not move the render clock. The gain over the baseline comes from Phases 2-3: F2 is within 1% of Phase 3's F mean, and that phase's same-arm spread was 3-7.5%.
- **The Stage 4 changes are about correctness, not speed.**
  - The label remux they remove costs 0.11 s on this 91 MB file. That is ~2 s at 50k frames.
  - The override-track copy saves an AAC encode of the whole track, which was not measured at length.
- Swap rate is unchanged in both runs: 2,828 faces swapped (2,827 by identity lock + 1), the same as the baseline.
- Stage 3 in F2: SM 32.9% mean, 31.0 fps retired, 23.4 faces/s.

## 3. Quality and parity of the final run (measured)

| Check | Result |
|---|---|
| Frame count | 3,000 = 3,000 (F1, F2, baseline; `nb_frames` and decoded count) |
| **SSIM vs `baseline_out.mp4`** | F2 mean **0.99726**, min 0.99460; F1 0.99716 / 0.99460 |
| **PSNR vs `baseline_out.mp4`** | F2 avg **53.80 dB**, min 50.52; F1 53.64 / 50.48 |
| Null control F2 vs F1 (same code) | SSIM 0.99720, PSNR 53.69 dB: the floor. The candidate equals the null. The brief's 55 dB gate is unattainable even by HEAD against itself (03 §4). |
| Frames < 35 dB | 0 in every comparison (a dropped or reordered frame would collapse to 20-30 dB) |
| ArcFace identity drift (220 frames) | F2 vs baseline mean 0.00297, p95 0.00515; null F2 vs F1 0.00305, p95 0.00478 |
| `ffprobe` video | hevc, 1280x720, yuv420p, tv range, bt709 / bt709 / bt709, 30/1: identical to the baseline (`quality_gate.py` metadata_match) |
| `ffprobe` audio | aac 44.1 kHz stereo, start 0.000, 100.008 s (4,308 packets): identical to the baseline |
| A/V drift, decode-level (`tools/av_drift.py`) | mid-file **0 samples**, tail **0 samples**, correlation 1.0. The first 4 s of this clip are silent, so no head reading is possible. |
| Synthetic-media label | present (`synthetic_media=true` and comment), now written by the Stage 4 mux, inside the verified file |

### Memory over sustained frames (measured; `nvidia-smi dmon` fb + psutil RSS of the render process)

| Frame | F2 RSS | F2 free RAM | F2 GPU memory | F1 RSS | F1 GPU memory |
|---|---|---|---|---|---|
| 200 | 11.02 GB | 6.34 GB | 5,961 MB | 10.18 GB | 6,289 MB |
| 700 (first target frames) | 13.78 GB | 3.82 GB | 8,368 MB | 14.03 GB | 8,631 MB |
| 1,000 | 14.19 GB | 2.41 GB | 8,331 MB | 14.16 GB | 8,594 MB |
| 2,000 | 13.33 GB | 3.40 GB | 8,381 MB | 13.31 GB | 8,335 MB |
| 3,000 (final) | 10.86 GB | 5.97 GB | 8,039 MB | 10.87 GB | 7,981 MB |
| **Slope, frames 1,000-3,000** | **-1.70 GB per 1,000 frames** | | **-6 MB per 1,000 frames** | -1.90 GB | -71 MB |

- **No leak.** Both RSS and device memory fall over the steady part of the render.
- Frame 200 against the final frame reads +0.7 to -0.2 GB RSS and +1.7-2.1 GB VRAM, but frame 200 precedes the first target face (frames 0-~750 swap nothing). The models and stabiliser buffers allocate when swapping starts, so that difference is warm-up, not accumulation. Frame 1,000 against frame 3,000 is the like-for-like comparison.
- The host had only ~15-16 GB free before each run (other desktop applications held ~16 GB) and fell to 1.8-2.4 GB free at Stage 3's peak.

## 4. Task 1: Stage 4 (audio mux) fast path

Sites: `roop/core.py` (the Stage 4 caller), `roop/finalize_output.py finalize_render()`, `roop/util_ffmpeg.py restore_audio()` / `_restore_audio_impl()` / `mux_with_audio_track()`, `roop/synthetic_label.py`. Tests: `app/tests/test_stage4_mux_fastpath.py`, 14 tests, all of which fail on the old code.

**What was already right (measured, not assumed).**
- The video is always `-c:v copy`.
- The source's own audio is `-c:a copy`, with a sample-exact trim through the MP4 edit list.
- `+faststart` is set for MP4/MOV.
- The output is bounded by the video's length, never `-shortest`.

Measured on synthetic sources:
- AAC in MP4/MOV, PCM in MOV, MP3 in AVI.
- Untrimmed, trim at 0, trim at 31 and 149 frames.
- Head and tail drift 0.000 ms; video packet hash identical to the intermediate.

**Defects found and fixed:**

| Defect | Evidence | Fix |
|---|---|---|
| An untrimmed render passed an input `-ss 0`. On AVI, FFmpeg answers "could not seek to position 0.000" and drops the head of the audio. | MP3-in-AVI: audio starts 1,296-1,306 ms after the video. Stage 4 rejected the render and kept only the intermediate. | No seek when the trim start is 0 / None. Now 0 samples of drift. |
| An audio codec the MP4 muxer refuses (WMV's wmav2, ADPCM, mu-law) failed the copy, and with it the render. | "Could not find tag for codec wmav2"; Stage 4 FAILED. | On a refused copy, the audio alone is encoded to AAC (`mux_with_audio_track`, sample-exact cut); the video stays a copy. Trimmed WMV: ok, drift <=0.38 ms. |
| The synthetic-media label was a second stream-copy remux of the whole file, after Stage 4 had verified it. | It dropped the audio's end edit: a trimmed render's audio ran 5-21 ms past the last frame, where the verified file was -0.02 ms. | `metadata=` tags are written by the mux itself (`util_ffmpeg._metadata_args`, `+faststart+use_metadata_tags`). Stage 4 verifies the labelled file. The core skips the second remux when `result["labelled"]`. |
| A dub (`override_audio_path`) was always re-encoded to AAC 192k: a generation of loss, and a full audio encode. | Code path; the AAC dub test patches the encoder to raise. | An AAC dub with no slip is stream-copied with the same edit-list exact cut, on the video's timing: 0 samples drift, untrimmed and trimmed. MP3 copied but sat 0.98 ms off after a trim, so MP3 and WAV still go to AAC. A slip still re-encodes (it needs a decoded cut). |
| `-vsync cfr` beside `-fps_mode cfr` | deprecation warning | removed (same option) |

**Left open (measured, not fixed):**
- An **untrimmed WMV** source still fails Stage 4. Its audio comes out 68 ms off; the ASF stream timing is the likely cause, and its decoded head does not even correlate cleanly with its source. Stage 4 rejects it honestly and keeps the intermediate, as before this phase.
- PCM audio is copied into an MP4 as `ipcm` (FFmpeg 8 can do this). Browsers, including the app's own player, are not known to play it. Unverified in a browser.
- The untrimmed MP4 path keeps up to one AAC packet (8 ms here) of audio past the last frame. The baseline had the same; it is within one frame.
- **A trimmed render's audio header overstates its length.**
  - On the 3-stage test's 155-frame trim, `ffprobe` stream `duration` says 5.224 s, but the audio decodes to 5.170 s against 5.167 s of video.
  - The header counts the AAC packets that straddle the cut; the edit list discards their excess, which is what makes the trim sample-exact. Players and decoders apply the edit list.
  - Before this phase, the synthetic-label remux dropped the edit list, so labelled outputs showed a "clean" header. `test_pipeline_3stage_sync_and_fps` read that header and failed once the remux was gone.
  - The test now measures decoded audio: what a player hears, still held to one frame.
  - Any tool that shows the stream header duration will show the longer value for a trimmed render.

## 5. Task 2: multi-GPU (`roop/distributed_render.py`)

**Hardware: one GPU** (`nvidia-smi`: RTX 4070, `GPU-3f8c5410-…`). Single-vs-multi-GPU throughput **cannot be benchmarked here**. The section below is the code audit, unit tests with stubbed GPUs, and an attempted one-GPU distributed run.

### What the runner already did (verified by test)

- **Dynamic, not static, assignment.** All workers pull from one shared queue, so a faster GPU takes more chunks. New test: a 4x faster stub GPU takes >=7 of 10 chunks.
- **Per-GPU isolation.** Each chunk is its own `run.py` process with `CUDA_VISIBLE_DEVICES=<uuid>` and `--cuda_device_id 0`.
- **Keyframe-aligned, lossless chunks.**
  - Chunks start on an IDR, checked on the first NAL, not only the K flag, and on the packet hash.
  - Slices are `-c:v copy`.
  - The join is `-f concat -safe 0 -c:v copy`, followed by frame-count and duration checks.
  - Audio is muxed once, onto the joined video.

### Defects found and fixed (each pinned by a test that fails on the old code)

| Defect | Site | Fix |
|---|---|---|
| **NVML ignores `CUDA_VISIBLE_DEVICES`.** A worker pinned to GPU 1 read GPU 0's free memory through `nvmlDeviceGetHandleByIndex(0)`, so the VRAM governor planned its batch cap against the wrong card. On a mixed pair this is an OOM risk, and VRAM-safe batch sizes per GPU were not actually per GPU. | `vram_governor._nvml_device` and 9 more sizing / telemetry sites | `roop/gpu_identity.nvml_handle()` maps CUDA device N of this process to its NVML handle: by UUID from the mask, by index under `CUDA_DEVICE_ORDER=PCI_BUS_ID`, or by torch's device UUID when CUDA is up. Workers get `CUDA_DEVICE_ORDER=PCI_BUS_ID`. Tests: `app/tests/test_gpu_identity.py` (7). |
| Every chunk "failed" on Windows: `_run(text=True)` decoded the child's UTF-8 output with the ANSI code page and raised in the reader thread, so `stdout` was `None`. | `_run` | `encoding="utf-8", errors="replace"`. Child `PYTHONIOENCODING=utf-8`. A failed chunk's log is now written. |
| Every chunk render stopped at once with "target media is no longer loaded": the chunk project's target entry lost the `target_media_id` its settings refer to. | `_project_for_chunk` | The id is carried onto the slice's entry. The test drives the headless loader (`project_render._checkpoint_from_project`). |
| The joined deliverable had no synthetic-media label: the final remux maps the source's metadata. | `render_distributed` | The label is passed to the mux (or `label_file` on a silent output). |

### Hardening (new)

- **Chunk sizing, `--chunk-seconds auto` (new default):**
  - Chunks are equal, and their count is a multiple of the worker count, up to 3 per worker, each >= 9,000 frames when the clip allows.
  - One GPU means one chunk: an extra chunk only adds a process start and a seam.
  - Cuts land on the keyframe nearest each equal share (`plan_chunks(n_chunks=…)`).
  - Why the old default was wrong: 10 s chunks (300 frames, ~16 s of work) paid ~45 s of process start each. Why not uneven counts: 5 equal chunks on 2 equal GPUs make one card render 3/5 of the clip (a 20% longer wall clock).
- **RAM guard.**
  - Concurrent workers are capped at `available RAM // --worker-ram-gb` (default 17 GB, from the 16.7 GB RSS peak in 01). The runner says when it runs fewer workers than GPUs.
  - On this 31.7 GB desktop, with ~16 GB free, two render processes do not fit. The guard would run one at a time instead of swapping or being killed.
- **Seam timeline check.**
  - After the concat, every video timestamp must be exactly one frame period after the last.
  - This catches a duplicated or dropped frame at a seam that the count and duration checks can both miss. The test drops one frame: 599 timestamps and a 66.7 ms step.
- **Per-GPU throughput log.** Each chunk logs its wall time and fps including process start, and each GPU gets a total line, so a heterogeneous pair's real speed ratio is visible after a run.
- **Per-GPU VRAM-safe batch size.** The child's VRAM governor reads its own card through NVML (above). `HardwareProfiler`, whose VRAM figures size the auto pools and batches, used to overwrite torch's correct per-device numbers with `nvidia-smi --id=0`, i.e. physical GPU 0. It now asks for the worker's own card by UUID (`gpu_identity.smi_id`), and an `nvidia-smi` reply that is not a data row keeps torch's figures. This is unit-tested with a faked two-GPU `nvidia-smi` (`app/tests/test_gpu_identity.py`); it has not been seen on a real two-GPU host.

### The one-GPU distributed run

- **D1** (frames 0-3131, 3 chunks of 1,031 / 1,200 / 900 frames at keyframes 1031 and 2231) found the UTF-8 and `target_media_id` defects: every chunk failed. A distributed render has therefore not been able to complete on this setup.
- **D2**, after the fixes, was **stopped by Claude Code's low-memory guard during chunk 0**. The chunk process had 10.5 GB RSS and 5.3 GB of RAM was free. It was not restarted without your go-ahead.
- So **seam quality (cold trackers at each chunk start) and the per-chunk fixed cost are unmeasured.** The projection below uses ~45 s per chunk: startup + teardown + Stage 4 of a single run.

## 6. 50,000 frames / 30 minutes: feasibility

Target: 1,800 s, i.e. 27.78 fps end to end. Per-frame costs from F2: S1 2.46 ms, S2 14.01 ms, S3 31.89 ms. Fixed: startup 41.3 s, teardown 2.5 s, Stage 4 ~10 s at 50k frames. Scenario B scales Stage 3 by the baseline's 43.7 / 36.2 for "target on every frame".

| | S1 | S2 | S3 | Fixed + S4 | **Total** | fps | vs 1,800 s |
|---|---|---|---|---|---|---|---|
| Baseline (01), scenario A | 123 s | 723 s | 1,812 s | ~67 s | 2,725 s (45.4 min) | 18.3 | 1.51x short |
| **Final, one 4070, scenario A** (projection) | 123 s | 701 s | 1,595 s | ~54 s | **2,473 s (41.2 min)** | 20.2 | **1.37x short** |
| **Final, one 4070, scenario B** (projection) | 123 s | 701 s | 1,925 s | ~54 s | **2,803 s (46.7 min)** | 17.8 | **1.56x short** |
| Two 4070-class GPUs, auto plan (4 chunks of 12.5k), A (projection) | | | | 2 x 45 s per GPU + ~20 s join | **~1,320 s (22 min)** | ~38 | meets |
| Two 4070-class GPUs, B (projection) | | | | | **~1,485 s (24.8 min)** | ~34 | meets |

**Single GPU: not met, and no remaining lever inside the brief's no-quality-compromise rules closes it.**
- Stage 3 alone (1,595-1,925 s) is 89-107% of the whole 1,800 s budget.
- The GPU is 33% busy during Stage 3: **the ceiling is not the 4070.** It is the interpreter lock that serialises the ten Stage 3 workers (03 §2), plus Stage 2 (701 s) running before Stage 3 instead of beside it.
- Both remaining levers are architectural changes, not tuning:
  - per-face work in processes, or one native call for the mask / matte / blend chain;
  - Stage 2 pipelined into Stage 3.
- **Caveat:** Stage 2 at full length (55,961 frames) is still unmeasured. The uncontrolled 21-30 fps seen in the UI (01 scenario C) would add 1,000-1,700 s.

**Multi-GPU: met on paper with two GPUs, with these binding conditions:**
1. **RAM is the ceiling on this machine.**
   - Each render process peaks at ~15 GB RSS.
   - Two concurrent workers need roughly 34 GB *available*.
   - This 31.7 GB desktop has ~16 GB available with its usual desktop applications open, so it can run one worker. A second GPU in this box would sit idle (the new guard enforces that rather than risking an OOM).
   - Two GPUs need either a host with >=48 GB, or one GPU per machine.
2. The per-chunk fixed cost (~45 s) and Stage 2 per chunk are carried over from single-process runs. The distributed path itself has **not yet completed a measured render** (§5).
3. Chunk seams restart the trackers and stabilisers cold. The quality of those seams is unmeasured. The auto plan keeps the count at 2-6 seams for 50k frames.

## 7. Reproduce

Hardware and software: Windows 11 Pro 10.0.26300; i9-14900K (24 cores / 32 threads); 31.7 GB RAM; RTX 4070 12 GB, driver 621.40; Python 3.10.20; onnxruntime-gpu 1.23.2 (TensorRT EP); TensorRT 10.9.0.34; PyTorch 2.7.0+cu128; FFmpeg 8.1.2.

Active models (from the run log):
- Detector: retinaface_r50, 640 px, TensorRT FP16, confidence >= 0.60, Selected face with identity lock.
- Swapper: hyperswap, TensorRT mixed.
- Restore Ultra (RestoreFormer++, TensorRT, CUDA graph on). Faces <= 320 px take the DoG bypass: `auto_bypass_restorer_native_swap`, the user's setting.
- Mask: RealityUX (BiSeNet + occluder).
- Encoder: hevc_nvenc p5, quality 14. Audio kept.
- Workers: 10 (auto).

```
# slice project (fresh id; only in/out, id and output name change)
app/env/Scripts/python.exe benchmarks/tools/make_slice_project.py app/projects/4a6e3d52e08144a2.roop <dir>/proj.roop 0 3000 <repo>/benchmarks p4_F2.mp4 perf_p4_F2
# render (stabiliser geometry pinned, as in Phase 3); the output lands in app/output/
ROOP_STAB_CHUNK_MB=1513 PYTHONUNBUFFERED=1 app/env/Scripts/python.exe run.py --project <dir>/proj.roop --render
# telemetry alongside: nvidia-smi dmon -s pucvmt -d 1 -o T ; psutil 1 s sampler
# stage windows / quality / identity / A-V
benchmarks/tools/render_marks.py <run dir>
benchmarks/tools/quality_gate.py benchmarks/p4_F2.mp4 benchmarks/baseline_out.mp4 --json out.json
benchmarks/tools/identity_drift.py benchmarks/p4_F2.mp4 benchmarks/baseline_out.mp4      # run from app/
benchmarks/tools/av_drift.py benchmarks/p4_F2.mp4 app/temp/api_uploads/Exe0bw21psqmoriginal.mp4 --start-s 0
# distributed (needs an H.264/H.265 source and keyframe-aligned trim; 3131 is a keyframe of this clip)
app/env/Scripts/python.exe app/roop/distributed_render.py --project <dir>/proj.roop --output <out>.mp4 [--chunk-seconds auto|S] [--worker-ram-gb 17] [--work-dir <dir>]
```

Not committed: `benchmarks/p4_F1.mp4`, `p4_F2.mp4` (render outputs) and the run logs (session scratchpad). Each run appended to `app/run_history.json` and wrote a checkpoint for its `perf_p4_*` project id, as in 01-03.
