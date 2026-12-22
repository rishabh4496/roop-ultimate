# Phase 6 — CUDA Streams and CUDA Graphs

**Recorded:** 2026-08-28

This phase keeps CUDA execution hardware-adaptive. The RTX 3060 Laptop and
RTX 4070 Desktop are separate validation identities; no stream, graph, or
benchmark result is reused between them.

## Runtime policy

`roop.runtime_optimizer.CUDAGraphManager` exposes a bounded stream policy:

| Capability profile | Application streams | TensorRT auxiliary streams | Safe overlap rule |
|---|---:|---:|---|
| detected VRAM below 7 GB | 1 | 0 | serial; protects the RTX 3060 memory/RSS tier |
| detected VRAM at least 7 GB | at most 2 | at most 1 | only independent work with distinct contexts and no shared mutable buffer |

The policy uses detected VRAM/CUDA availability and workload independence,
not GPU model names. Explicit settings remain authoritative. The existing
TensorRT `-1` auxiliary-stream setting continues to delegate to TensorRT when
the user has not selected a bounded value; the new runtime profile records the
bounded recommendation without silently overriding that explicit setting.

### Frame inference recovery

The A-tier Stage 2 guard in `roop/trt_health.py` checks TensorRT outputs before they leave the session or fixed I/O slot. GPU buffers are checked on-device and the guard reads the resulting health flag. Failed calls are replayed on a lazily created CUDA EP session on the same device, using the original host feeds or a reconstructed binding to the caller's device buffers. CUDA graph capture stays on the primary path. A CUDA replay completes before the caller consumes its result and does not use a device-wide synchronization. The first failure for an operation is logged.

The ORT deadline defaults to 30 seconds and can be set with `ROOP_TRT_FRAME_TIMEOUT`. The watchdog requests ORT termination and replay begins after the primary call relinquishes its buffers. Native TensorRT has no comparable cancellation hook. A stuck driver or kernel can prevent the operation from returning. If CUDA replay fails, the frame dispatcher raises the failure instead of letting the writer emit an original frame.

## Candidate audit

| Candidate | Shape/dependency audit | Action |
|---|---|---|
| TensorRT auxiliary streams | TensorRT owns the internal streams. Contexts are distinct only when the existing session pool leases distinct sessions. | Accepted as a bounded policy/diagnostic recommendation; no extra application streams created. |
| LivePortrait appearance + motion | Independent model sessions can overlap. The appearance→warping device buffer has a real dependency. | Existing overlap retained; `synchronize_outputs()` remains mandatory before warping. A second motion context remains opt-in and VRAM-bounded. |
| GPEN 256 Pro GPU filter | Fixed candidate shapes are possible, but input uploads, output CPU transfer, and a low-texture branch dominate the small filter. | Graph runner implemented behind `ROOP_CUDA_GRAPH_FILTER=1`, but rejected for production after A/B. |
| UltraMax filter | `gain`, `sigma`, target size, input addresses, and host transfer vary per call. | Rejected; normal FP32 path retained. |
| Enhancement pipelines | Model output, color transfer, masks, stabilization, and paste buffers have ordered dependencies and mutable ownership. | Rejected; no unsafe cross-stage stream sharing. |
| Repeated face inference | Existing per-context `SessionPool` is the safe unit of concurrency. | Retained; no shared execution context or global synchronization added. |
| Upscaling tiles | Tile dimensions and paste destinations can change; the shared IO binding is not thread-safe. | Rejected for graphs/extra streams; existing parallel path uses independent sessions/plain runs. |

## CUDA Graph runner and invalidation

`CUDAGraphRunner` warms each static input, synchronizes once before capture,
captures one fixed execution path, and replays by copying into stable input
addresses. Replay does not add a device-wide synchronization. A runner is
owned by one worker thread because its static buffers are mutable.

The GPEN 256 Pro candidate key invalidates on:

- model/filter identity;
- input shape and batch dimensions;
- NumPy strides/dtype and CUDA device;
- target-size/configuration changes;
- runtime profile and TensorRT schedule identity;
- precision identity.

Release also drops the runner. Any capture or replay failure returns to the
existing FP32 GPU filter and then the established CPU fallback.

## RTX 4070 validation

Hardware/software: RTX 4070, SM 8.9, 11.99 GiB VRAM, CUDA 12.8,
TensorRT 10.9.0.34, ONNX Runtime 1.23.2, driver 610.88.

The GPEN 256 Pro filter was warmed, captured, and replayed:

| Arm | Mean filter time | Output result |
|---|---:|---|
| normal FP32 GPU filter | 1.67 ms | reference |
| captured/replayed graph | 2.06 ms | finite, max difference 0, including low-texture grain case |

Replay was approximately 23% slower because each call still needs host→device
input copies and a device→host output copy. It is therefore not enabled by
default and is not counted as an FPS gain.

The unchanged end-to-end quick benchmark measured:

- enhanced composite: **31.23 FPS**;
- heavy composite: **23.93 FPS**;
- stage samples: approximately **9.8–10.3 GB free VRAM**.

The provider-level `ROOP_TRT_CUDA_GRAPH=1` arm did not reach its first detector
steady-state result after approximately two minutes while building/capturing
the fresh graph cache. No FPS or quality pass is claimed for that arm; the
global TensorRT graph option remains opt-in and is not treated as a production
optimization.

## RTX 3060 validation

**PENDING — physical RTX 3060 Laptop was unavailable in this session.** No
RTX 4070 timing, graph cache, or stream result is copied to the RTX 3060.

Required exact test on that device:

1. Run the same capability probe and stream-policy report.
2. Run GPEN 256 Pro normal vs warm/capture/replay with the same input shapes.
3. Verify output difference, finite/collapse guards, capture invalidation, and
   graph failure fallback.
4. Run the identical real-video workload and record end-to-end FPS, latency,
   VRAM, RAM/RSS, GPU utilization, and synchronization/queue behavior.
5. Rerun the unresolved Phase 4 strict `<2.5 GB RSS` two-face gate.

The prior RTX 3060 Phase 4 result remains approximately 2.82–2.83 GB RSS and
blocked. This Phase 6 change does not erase that blocker.

## Decision

The accepted Phase 6 result is bounded, capability-driven stream policy plus
preservation of the already-safe LivePortrait/session-pool overlap. The graph
runner is implemented with complete invalidation and fallback semantics, but
the measured GPEN 256 Pro graph is rejected from the default runtime because
it reduces per-filter throughput and has no demonstrated end-to-end FPS gain.

## RTX 4070 stream A/B follow-up

The same warm `roop.bench --profile quick --no-apply` workload was run with
`ROOP_TRT_AUX_STREAMS=0` and `ROOP_TRT_AUX_STREAMS=1`, with global TensorRT and
GPEN filter graphs disabled. The runs used separate cache namespaces:

| Setting | GPU work/frame | Enhanced composite | Heavy composite | Standard composite | VRAM free during stages |
|---|---:|---:|---:|---:|---:|
| aux=0 | 50 ms | 32.58 FPS @ 12 threads | 29.11 FPS @ 12 threads | 70.95 FPS @ 32 threads | 9.8–10.3 GB |
| aux=1 | 51 ms | 29.57 FPS @ 12 threads | 24.08 FPS @ 12 threads | 66.59 FPS @ 32 threads | 9.6–10.3 GB |

Detector/recognition/landmark/swap/enhancer stage rates were similar, but aux=1
did not improve the composite and reduced the heavy workload. RealityUX DFL
XSeg reported invalid throughput in both arms while BiSeNet remained finite;
that benchmark issue is retained as an error row, not converted to a zero.
The 4070 decision is therefore to retain capability-driven bounded policy and
the user/configurable TensorRT setting, while not enabling aux=1 as the default.
No RTX 3060 conclusion is drawn from this A/B.

## Stage 3 — zero-copy enhancer ring (2026-10-18)

`roop.optimized_processor.ZeroCopyBufferPool` (`get_zero_copy_pool(device)`) holds, per enhancer
resolution (built on first use, so a 512-only run never pays for 1024), a ring of `SLOTS = 4`
contiguous CUDA input and output tensors, each with a `torch.cuda.Event`.

| Rule | Where it is enforced |
|---|---|
| Slot = `frame_idx % 4`, or a lease counter when the enhancer has no frame index (`Run()` has none) | `ZeroCopyBufferPool.lease` |
| A lease takes the slot's lock, runs on the thread's own CUDA stream, and `wait_event`s the slot's event; leaving it records the event | `lease` |
| ORT runs on its OWN stream, so `wait_event` cannot order it against Torch: a host wait on `slot.ready` before the run and `synchronize_outputs()` after | `ZeroCopySlot.run` |
| Everything handed to `bind_input` is dense: `load()` gathers a strided source with `copy_` | `ZeroCopySlot.load` |
| A Torch-owned OUTPUT pointer only when the session declares the full static output shape (GPEN Realistic, RF++: measured byte-identical under TensorRT). A dynamic output (CodeFormer) stays ORT-owned, copied to a fresh Torch tensor — a Torch pointer there striped faces. Exception: UltraMax since 2026-12-10 binds a Torch output with an explicit `(1,3,512,512)` shape through `UltraMaxCudaSlot`, measured bit-identical to the ORT-owned route (section at the end) | `run(output_is_static=...)`, `enhance_common.ort_cuda_output_to_torch` |
| Lock order is ring slot, then session lease (`exclusive`); a nested lease on one ring raises | `lease`, `_zero_copy_ready` callers |
| The binding is cleared after every run, so a later host-path call cannot write into a slot it no longer holds; every host path rebinds its own output | `ZeroCopySlot.run` (`finally`), the three `Run()` host branches |
| A ring that would leave less than the VRAM governor's margin (1.5 GB) free is built with fewer slots; `stats()` carries allocated / peak MiB | `_ring`, `stats` |
| Job end and cancel free the rings (waits for in-flight leases) and empty the Torch cache; `scope(*iobindings)` does the same for a block, on error or `KeyboardInterrupt` | `core.release_resources`, `release`, `scope` |

Wired: `Enhance_GPENRealistic`, `Enhance_RestoreFormerPPlus` (ONNX Runtime session; the opt-in
native engine keeps the host path) — both default ON, `ROOP_ZEROCOPY_ENHANCE=0` returns them to
the host path. `Enhance_UltraMax` no longer uses the ring: since 2026-12-10 it runs every session through
its own `UltraMaxCudaSlot` (see "UltraMax slot pool" at the end of this file), and `ROOP_ULTRAMAX_TRT_RING`
is gone.
The compositor still takes NumPy, so ONE device-to-host copy of the finished uint8 face remains per
face; removing it means changing the merger API, not the enhancers.

## Enhancer networks under CUDA graphs, auto-tuned per GPU (2026-12-05, RTX 4070)

Every ONNX face enhancer asks `roop/processors/graph_tune.py` once per GPU whether its network runs faster under a CUDA
graph: GPEN 256/512/1024/2048, GPEN Ultimate, GPEN 256 Pro, GPEN Realistic, GFPGAN, CodeFormer (both tiers), UltraMax,
RestoreFormer++ and Restore Ultra. The verdict is per network, provider chain and machine. A graph removes kernel-launch
cost, so it pays on small, launch-bound networks and hardly at all on big ones. Unlike the GPEN 256 Pro *filter* graph
above (rejected, 23% slower), the GPEN-256 *network* gains. What the tune decided on the RTX 4070
(`docs/perf/enhancer_graph_2026-12-05/`):

| Network | TensorRT | CUDA EP (RTX 3060 route) |
|---|---|---|
| GPEN-256 (GPEN 256, GPEN 256 Pro) | on, +10% | on, +13% |
| GPEN-512 (GPEN, GPEN Ultimate, GPEN Realistic) | off: +3.1-3.5% single-threaded, -1.5 to -2.6% at 4 threads | off (+2%, and the output moved by 1.3e-3) |
| CodeFormer (FP32 tier) | on since the float32-`w` copy (below): +8.8% tune, +7.0% `Run()` one thread, +2.5% at 4 threads | on, +6.9% |
| UltraMax | **off since 2026-12-10** (section at the end: a graphed slot run from render workers aborted renders). Before that, on since the float32-`w` copy and its own batch-1 profile (below): +8.9% tune, +4.0% one thread, +10.5% at 4 threads | cannot capture |
| CodeFormer fp16 tier (same file as UltraMax) | **off by default** (`graph_tune.DEFAULT_OFF`): +6.1% on one thread, -9.4% / -15.0% at 4 threads in two runs | cannot capture |
| GFPGAN, RestoreFormer++, Restore Ultra | off, under 5% | off, under 5% |

| Rule | Where it is enforced |
|---|---|
| A graph replays captured device addresses, so a graphed session owns one `FixedIOSlot`: EVERY input and output bound to one ORT-owned device buffer for life. It is never run through any other binding | `graph_tune.FixedIOSlot`; each processor's `Run` |
| Outputs the model leaves symbolic (CodeFormer, RestoreFormer++) are sized from one plain run and stored with the verdict | `graph_tune.probe_outputs`, `decide` |
| The slot's host copies run on its own NON-BLOCKING stream. `update_inplace` / `OrtValue.numpy()` copy on the legacy default stream, which stalls every other context | `FixedIOSlot._copy` |
| The zero-copy ring (RestoreFormer++, GPEN Realistic; UltraMax until 2026-12-10) hands a graphed slot its tensor device-to-device. The output is copied out of the ORT-owned buffer, never bound into torch memory | `FixedIOSlot.run_device` |
| Capture is enabled on the LEADING GPU provider only. In a TensorRT chain the CUDA EP fallback does not capture | `graph_tune.graph_providers` |
| A graph is kept only if its output is finite and within 1e-3 of the plain output for the image AND for a changed value of every other input, and it is >= 5% faster. Under TensorRT a graph froze CodeFormer's fidelity weight (output off by 2.1 in [-1, 1], 52/255 per pixel); the check now refuses it | `graph_tune.measure`, `verdict` |
| 5%, not 3%: the 512-px GPEN networks cleared 3% single-threaded and lost throughput at 4 threads | `graph_tune.MIN_GAIN` |
| The verdict is cached under `backend_manager.cache_namespace` + provider options + model. A timing taken with under 5% VRAM free is not cached; a wrong graph is cached whatever the memory; an out-of-memory capture is not cached | `graph_tune.decide` |
| The tune uses the processor's own plain session as its plain arm where one exists, so it holds one extra session, not two | `plain_session=` in the processors |
| `ROOP_ENHANCER_GRAPH=0/1` pins every network; `ROOP_ENHANCER_GRAPH="gfpgan:0,codeformer:1"` pins some; `ROOP_GPEN256_GRAPH` still pins GPEN-256 | `graph_tune.pinned` |
| A network whose graph passes the one-thread tune but measured slower in a thread pool is off unless the environment pins it on. The tune times one thread and cannot see it | `graph_tune.DEFAULT_OFF` |
| **A graph is recorded per calling thread** (ORT keeps it in the EP's per-thread context), so every new worker thread re-records mid-render. ORT records in `cudaStreamCaptureModeGlobal`: while one thread records, every other thread's unsafe CUDA call fails (`operation not permitted when stream is capturing`, `CUDNN_FE` errors). On the CUDA EP a graphed swapper at 4 threads ran at 0-50% of plain and RetinaFace r50 crashed. Each graphed slot therefore runs on ONE dedicated thread for life, and records at creation, under a process-wide lock | `graph_tune._PinnedThread`, `capture`, `_capture_lock` |
| **The slot's thread must not keep the slot alive.** Its loop held the last call's closure (`lambda: self._run_many(feed)`) while it waited for the next call, so no graphed slot was ever freed: its twin session, TensorRT engine and bound buffers lived for the rest of the process, and `__del__` (the only thing that closes the thread) never ran. Found 2026-12-07 when the full test suite filled the 12 GB card; it leaked on every `ProcessMgr` rebuild in the app too. The loop drops its references before it waits (`test_a_dropped_slot_is_freed_and_its_thread_exits`) | `graph_tune._PinnedThread._loop` |
| **The TensorRT resource manager accounts for pools; it does not own them.** It holds each registered pool by weak reference, and a pool that dies unregisters itself (its width decision re-opens, as `unregister` does). Holding them strongly kept every pool whose owner was dropped without `release()` resident, sessions included, and still charged to the budget (`test_the_registry_does_not_keep_a_dropped_pool_alive`) | `session_pool.TensorRTResourceManager.register`, `_forget` |
| A graph cannot see a value computed outside the captured engine. Both CodeFormer exports declared the fidelity weight `w` float64, which TensorRT does not take, so ORT cast it outside the engine and the graph replayed the captured cast output. The processors now load a copy whose `w` is float32 (`Cast(to float)` becomes `Identity`; arithmetic unchanged), written once to `models/CodeFormer/w32/` under the same file name so every stem-keyed policy still applies. Output identical to the original (difference 0); the graph follows a changed weight (difference 0). `ROOP_CODEFORMER_W32=0` restores the float64 export | `processors/codeformer_w32.py` |
| A TensorRT context reserves activation memory for its profile's MAX shape. `codeformer.fp16.onnx` (CodeFormer fp16 tier, UltraMax) has only a dynamic batch axis, so it got the generic batch band 1/8/16: tactics tuned for 8 faces, ~4.2 GiB per context, 8.9 GiB for the primary + 2 pooled contexts of a 12 GB card. Every caller sends one face, so its band is batch 1 only (owner decision 2026-12-06: the Stage 2 brief's 1..4 batch never got a caller; `test_ultramax_binds_an_explicit_batch_one_profile`). App, three contexts: GPU used 4,634 MiB with 1/1/4 -> 2,694 MiB, `Run()` 29.1 -> 27.4 ms; network 23.4 -> 22.1 ms; SSIM vs CUDA FP32 0.9875 (1/1/4 0.9871, 1/8/16 0.9851). If a batched caller is ever added, widen the band there; each card rebuilds once | `trt_shape_profile._BATCH_BAND_OVERRIDES` |

TensorRT builder level 5 for CodeFormer (FP32 tier, `precision_policy.BUILD_OVERRIDES["codeformerv0.1"]`): network
21.37 -> 20.95 ms, 19.14 ms under the graph (-10.4% together); SSIM vs CUDA FP32 min 0.983 (the shipped level-3 engine:
0.982). The build takes ~10 min once per GPU and driver. Level 5 for RestoreFormer++ (Restore Ultra): 39.30 -> 39.28 ms,
not adopted; it stays FP32 level 3 (owner instruction, 2026-10-18). Its graph is under 5% on both routes. Neither the
level nor the graph speeds Restore Ultra; its time is the network itself. `docs/perf/model_graph_2026-12-05/`.

Tests: `app/tests/test_graph_tune.py`. Its GPU cases drive several inputs through one captured graph and change
CodeFormer's weight inside a graph. Harnesses: `tools/bench_enhancer_graph.py` (network), `tools/ab_enhancer_graph_run.py`
(every enhancer's `Run()`, graph pinned off vs auto, one process per enhancer). RTX 3060 / 4060 hardware: not run; the
tune decides on the card.

## Swapper, mask and detector networks under CUDA graphs (2026-12-05, RTX 4070)

The same tune (`graph_tune.decide`, 5% bar, every output compared, one-time per GPU, network and chain) now covers the
swappers, the masks and the detectors. Kept by default: the masks (XSeg, XSeg-3, occluder on TensorRT). Off by
default: the swappers (no render gain, below) and the detectors (opt-in). Pins: `ROOP_MODEL_GRAPH=0/1`, or per network
(`ROOP_MODEL_GRAPH="swap_hyperswap_1a:0,mask_xseg:1"`). In-app A/B, graph pinned off vs auto, one process per model,
output difference 0 in every row (`docs/perf/model_graph_2026-12-05/app_swap_mask_detect/`):

| Model | TensorRT: tune / 1 thread / 4 threads | CUDA EP: 1 thread / 4 threads |
|---|---|---|
| HyperSwap 1a / 1b / 1c | +19-20% / +21% / +26-28% (**off by default**, below) | +23-24% / +10-16% |
| HiFiFace | +15% / +18% / +10% (off by default) | +16% / +13% |
| inswapper | +7% / +7% / +2% (off by default) | +6% / +4% |
| Occluder | on, +33% / +23% / +43% | cannot capture, plain |
| XSeg | on, +18% / +10% / +6% | cannot capture, plain |
| XSeg-3 | on, +30% / +23% / +39% | cannot capture, plain |
| Face parser (BiSeNet) | off, +2.5% | off, +2.0% |
| Detectors (opt-in, below), per frame | SCRFD bundle +1% / +2%; RetinaFace 10g -2% / **-24%**; r50 +3% / +34%; YOLOFace +6% / +25% | SCRFD +3% / -7%; 10g +7% / **-27%**; r50 +5% / +5%; YOLOFace cannot capture |

| Rule | Where it is enforced |
|---|---|
| **Swap graphs are off by default** (`graph_tune.DEFAULT_OFF_PREFIXES = ('swap_',)`). Real render, RTX 4070 TensorRT, s7.mp4 600 frames, 20 threads, swap not batched, counterbalanced: job +0.7% (noise), set-up +1.9 s. `ROOP_MODEL_GRAPH=swap_hyperswap:1` (or `=1`) turns them on | `graph_tune.pinned` |
| The swapper graphs only its batch-1 path. On a card with 10 GB or more (`batch_swap_enabled`, the RTX 4070) renders batch the swap across frames, and the batched sessions are not graphed, so a pinned-on swap graph can only run on smaller cards (RTX 4060 8 GB, a 6 GB RTX 3060) or with `ROOP_BATCH_SWAP=0`. It is also skipped with swap quantisation on and when TensorRT is disabled | `FaceSwapInsightFace._attach_swap_graph` |
| A call whose feed does not match the slot (shape or dtype) never reaches the graph: it raises in the swapper, and `GraphedSession.run` sends it to the plain session. A slot that raises once is dropped for good and the plain session carries on | `FixedIOSlot.matches`, `GraphedSession` |
| Detectors are **opt-in** (`ROOP_DETECTOR_GRAPH=1`). RetinaFace 10g lost 24-27% at 4 threads on both routes, and the detector and analyser pools are rebuilt mid-job while the reader decodes on the GPU; a recording at that moment is the cross-thread capture failure above. Only the 640 px input every caller uses is graphed; any other size runs plain. YuNet (OpenCV) and `retinaface_r50_gpu` (its own TensorRT engine) cannot take an ORT graph | `graph_tune.detector_graphs_enabled`, `attach_model`, `face_util._GRAPH_BUNDLE` |
| A session the canary or OpenVINO replaced is not graphed | `face_util._graph_bundle_models` |

**Render A/B** (`tools/render_graph_arm.py`, s7.mp4 600 frames, hyperswap + RealityUX mask, 20 threads, one process
per arm, off/auto/auto/off, identical swap counts): on TensorRT the enhancer + mask graphs cut the job 4.4% (UltraMax)
and 3.7% (GPEN 256) and add 1.7-2.9 s of set-up, so a 600-frame job is about even and longer jobs gain. On the CUDA
EP, GPEN 256's graph is neutral in a render (+0.5%, set-up +0.1 s). `docs/perf/model_graph_2026-12-05/README.md` §3.

Harnesses: `tools/bench_model_graph.py` (network alone), `tools/ab_swap_detect_graph_run.py` (each processor in the
app, `--part swap|detect|mask`, graph pinned off vs auto, one process per model, `--threads`),
`tools/render_graph_arm.py` (one render per process).

## Stage 12 — fork-join streams, GPU spatial ops, graphs for compositing (2026-10-19, RTX 4070)

Asked: XSeg on a second CUDA stream while the swapper/enhancer run (`event_crop_ready` / `event_mask_done`), every
`cv2` warp / blur / dilate / erode / colour op replaced by Torch GPU kernels, and a `torch.cuda.CUDAGraph` around the
fixed-shape compositing. Nothing was built; the measurements are below. The targeted code,
`optimized_processor.GpuFaceSwapProcessor` (`:2213`) and `MemoryStreamingProcessor` (`:2405`), has no production caller
(grep over `app/roop`, `app/tests`, `tests`, `tools`): the per-face loop that runs is `ProcessMgr` (`alignment` `:5482`,
`swap` `:6004`, `mask` `:6179`, `enhance` `:6334`, `blend` `:6890`) on 20 worker threads, each leasing its own TensorRT
context.

| Ask | Evidence | Verdict |
|---|---|---|
| XSeg ∥ swap on a forked stream | `app/tests/probe_stream_overlap_stage12.py`: one pair at a time 62.3 → 72.2 pairs/s (+15.9%), but frame workers T=2/3/4: plain 82.9 / 96.1 / 100.5 vs each forking 85.0 / 99.0 / 102.7 (+2.2-3.0%, inside the ~3% spread). T=6 plain 105.9. | The overlap is real and is already taken by running frames concurrently. Fork-join only helps the single-owner path (`ROOP_STAB_STREAMING=1`), which 09-24 measured at 3.4x slower than the threaded default; its best case (72 pairs/s) is below plain T=3 (96). Not built. |
| `cv2.warpAffine` → `grid_sample` | Built and reverted once in June 2026 (history from before the 2026-06-26 master reset, so not in this repo; recorded in the operator's notes: 1.1-40x slower per call at real call-site sizes). `CudaAffineBatch` (`optimized_processor.py:1732`) exists with 150 passing tests in `test_cuda_affine_batch.py` + `test_mask_roi.py`; resampling cannot match OpenCV's 1/32-pixel fixed point (3 grey levels), TF32 makes `affine_grid` ~5x worse. | Exists, dormant by design. Not wired. |
| `cv2.dilate` / `erode` → `max_pool2d` | `max_pool2d` is a square; the shipped kernel is `MORPH_ELLIPSE`: error up to 1.0 per pixel (`tools/bench_mask_gpu_morphology.py`). The CPU cost was the FULL-FRAME call, fixed bit-identically by `mask_roi.py`. | Rejected on parity. |
| `cv2` colour ops / NumPy blend on GPU | 600-frame regression render, live config, 20 threads (ROOP_PROFILE): `blend` 37.1 ms/call + `lighting` 7.2 + `alignment` 2.9 = 33.9 s of `frame_total`'s 276 s summed thread time (12.3%), an upper bound, not a speedup budget. The frame arrives as a host NumPy pipe from NVDEC and leaves as one to NVENC, so a GPU-resident compositor pays an upload and a download per face (the 23% slower graph row above). | Not built. |
| CUDA graph over the 512×512 compositing | Nothing in the compositor is on the device (see above); the one captured fixed-shape filter in this repo was 23% slower (`ROOP_CUDA_GRAPH_FILTER`). | Not built. |
| "cv2 calls force `cudaStreamSynchronize`" | OpenCV's CPU ops act on host arrays and never touch a CUDA stream. The syncs are the device-to-host copies at model output boundaries. `ROOP_PROFILE_DETAIL` cannot see them: its `gpu_event_ms` covers the PyTorch stream only (ORT/TRT run on their own streams) and its transfer bytes are "opaque", so its per-stage CPU and GPU-event times are equal. | Not demonstrable with this profiler; an `nsys` capture is the missing instrument. |

Same render: end-to-end 7.74 fps over 600 frames (wall 77.5 s; the timed render phase 13.58 fps), GPU util mean 48% /
peak 93%, ~6 frames in flight. The pre-existing frame is unchanged: removing GPU work moves the clock, redistributing
it does not. RTX 3060: not measured; TensorRT and the second stream are not admitted there (policy table above).

## UltraMax slot pool (2026-12-10, RTX 4070)

The UltraMax Stage 2 brief supplied `roop/processors/ultramax_cuda_slot.py` (`UltraMaxCudaSlot`,
`UltraMaxSlotPool`) to be adopted verbatim, with all UltraMax inference routed through it. The owner chose that
after the conflicts with this file were laid out. Every UltraMax session (TensorRT or CUDA EP) now owns one slot,
created on its first lease. The slot holds fixed Torch input / `w` / output buffers bound once and copies the result
into a fresh FP32 tensor before its lock is released. **UltraMax sessions are no longer graphed** (`self.graphed` is
always False and `graph_tune` is not consulted): see the 600-frame A/B below. Non-GPU sessions (DirectML, ROCm, MPS, CPU) and a face the device
route declines use `infer_numpy`. `Release` calls `close_all()` before the session pool is released. The slot pool
is never smaller than the session pool.

This replaced the graphed `FixedIOSlot` on a `_PinnedThread`, the zero-copy ring and the plain external binding,
and departs from two rules above (a third departure, a graphed session run from worker threads, was tried and
withdrawn):

| Rule above | What the slot does | Measured |
|---|---|---|
| A dynamic output stays ORT-owned (striped faces) | Binds a Torch output with the explicit shape `(1,3,512,512)` | Bit-identical, below |
| A graphed session runs only through its `FixedIOSlot`, on one pinned thread | **Withdrawn.** First shipped running the graphed TensorRT session from the calling worker thread (3087f97, cbf9074) | The rule held. 300 frames of the synthetic clip: 444 calls from 11 threads, 0 errors. 600 frames of `single/s7.mp4`: 2 of 2 arms aborted ~95 frames in (below). Now not graphed |
| UltraMax's non-finite guard returns the unenhanced face | `nan_to_num(nan=0, ±inf=±1)` on every result, so the guard no longer sees NaN from the network | Pinned by `test_the_slot_zeroes_non_finite_output_so_the_guard_no_longer_rejects_it`. Only the collapse guard can still reject a broken face |

Parity, `Run()` on 12 real crops from `single/s1.mp4`, fidelity 0.5, one process per arm:
- Null control (old route twice): difference 0 on both providers.
- New route vs old route: mean 0.0000/255, max pixel 0, on TensorRT (graphed) and on the CUDA EP.
- 4 threads x 3 shuffled rounds against each arm's own single-thread output: 0.
- The graph follows `w`: at fidelity 0.9, graphed and plain gave difference 0. Against the 0.5 output: mean 1.91/255.
- Per face, one thread: TensorRT 26.5 vs 25.5 ms; CUDA EP 133.0 vs 128.8 ms. Single timings only, not a speed claim.

Render: the regression benchmark's real render (300 frames 1080p, threads 20, live config, TensorRT, UltraMax graphed),
three arms new / old / new.
- The restorer bypass was patched off in the harness only. With the live `auto_bypass_restorer_native_swap: true` and
  hyperswap, every face of 320 px or less (all of this clip's) skips UltraMax. The stock regression run therefore
  calls `Run()` 0 times, and its baseline's `enhance` row reads 0 calls too: it cannot validate an UltraMax change.
- Each arm: `Run()` 444, swap 300/300. New arms: `infer_cuda` 444 from 11 threads, 2 slots, 0 errors, 0 non-finite raw
  outputs.
- Output video: new vs old 0 difference on all 300 frames; new vs new 0.
- 7.69 / 7.67 fps new vs 7.51 old: one run each, not a speed claim.

Harnesses: `tools/ultramax_slot_parity.py` + `tools/ultramax_slot_compare.py` (the parity runs above),
`tools/ultramax_render_slot_count.py` + `tools/compare_render_frames.py` (the render arms), and
`tests/test_ultramax_cuda_slot.py` (a real ORT session with UltraMax's IO signature and a symbolic output, plain and
graphed CUDA EP). RTX 3060: not run.

**600-frame A/B** (`single/s7.mp4`, threads 20, UltraMax forced onto every face, `ROOP_STAB_CHUNK_MB=1024`,
ABBA new / old / old / new, one process per arm; old = the pinned-thread graphed `FixedIOSlot` route of 71a7a0c).

First run, slot route WITH the graph: both new arms aborted about 95 frames into the timed render. A new worker's first
call recorded UltraMax's graph; meanwhile UltraMax's TensorRT enqueue failed, ORT's CUDA EP hit error 900 (`operation
not permitted when stream is capturing`), the swapper session fell to CPU, and the render stopped on
`ProviderAssertionError`. This is the cross-thread capture failure in the graph rules above. Old arms: 11.08 / 11.57 fps,
complete.

Second run, slot route WITHOUT the graph:

| Arm | Route | End-to-end fps | Pipeline fps | faces/s | Slot calls |
|---|---|---:|---:|---:|---|
| 1 | slot, no graph | 12.20 | 22.48 | 14.7 | 555 from 13 threads, 0 errors |
| 2 | pinned-thread graph | 11.38 | 21.42 | 14.0 | - |
| 3 | pinned-thread graph | 11.51 | 22.27 | 14.5 | - |
| 4 | slot, no graph | 12.14 | 22.93 | 15.0 | 555 from 13 threads, 0 errors |

- Pooled end to end: 12.17 vs 11.45 fps (+6.3%). Same-route spread: 0.5% new, 1.1% old. One ABBA set, not yet repeated.
- Pipeline: +3.9%.
- Every arm swapped 392/600 frames (`faces_seen` 495 in each), so both routes took one code path.
- Output video: 0 difference on all 600 frames, new vs new, old vs old and old vs new.
- Not measured: why the ungraphed slot route beats the graphed pinned-thread route. A plausible cause is that every
  graphed call queued through the single pinned thread; it is unverified.

## Provider admission (P8A, 2026-12-23)

A provider in ONNX Runtime's list is a hint. It is used only after `roop/device_profile.py:verify_route` built a small
convolution network on it, ran it, saw every operator execute there and got the CPU's numbers (within 1e-2; healthy
TensorRT is 1.5e-4 away). `gpu_preflight` asks this for TensorRT and CUDA, `backend_manager.canonical_provider_decision`
for ROCm, DirectML and CoreML. That function is the only place that decides a provider.

- A pass is stored in `models/runtime_profiles/device_checks.json`, keyed by GPU UUID, compute capability, VRAM, driver,
  ORT, TensorRT, CUDA, cuDNN, torch and Python versions. A failure gets one more try and is never stored; nor is a pass
  whose driver version could not be read.
- `auto` takes TensorRT, then CUDA, then the first of ROCm and DirectML that passes, then the CPU with the reason shown.
- `--cuda_device_id N` makes card N the only visible one before CUDA loads, so device 0 is that card everywhere.
- This proves the provider, not a model. Precision and fidelity per model stay with `precision_policy` and `aux_canary`.

Tests: `app/tests/test_p8a_device_profile.py`.
