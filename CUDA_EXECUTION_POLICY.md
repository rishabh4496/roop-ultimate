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
| A Torch-owned OUTPUT pointer only when the session declares the full static output shape (GPEN Realistic, RF++: measured byte-identical under TensorRT). A dynamic output (CodeFormer / UltraMax) stays ORT-owned, copied to a fresh Torch tensor — a Torch pointer there striped faces | `run(output_is_static=...)`, `enhance_common.ort_cuda_output_to_torch` |
| Lock order is ring slot, then session lease (`exclusive`); a nested lease on one ring raises | `lease`, `_zero_copy_ready` callers |
| The binding is cleared after every run, so a later host-path call cannot write into a slot it no longer holds; every host path rebinds its own output | `ZeroCopySlot.run` (`finally`), the three `Run()` host branches |
| A ring that would leave less than the VRAM governor's margin (1.5 GB) free is built with fewer slots; `stats()` carries allocated / peak MiB | `_ring`, `stats` |
| Job end and cancel free the rings (waits for in-flight leases) and empty the Torch cache; `scope(*iobindings)` does the same for a block, on error or `KeyboardInterrupt` | `core.release_resources`, `release`, `scope` |

Wired: `Enhance_GPENRealistic`, `Enhance_RestoreFormerPPlus` (ONNX Runtime session; the opt-in
native engine keeps the host path) — both default ON, `ROOP_ZEROCOPY_ENHANCE=0` returns them to
the host path. `Enhance_UltraMax` uses the ring for its input; on TensorRT it stays on the host path
unless `ROOP_ULTRAMAX_TRT_RING=1` (see `docs/perf/stage3_zero_copy_ring_2026-10-18.md`).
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
| CodeFormer, UltraMax | **off: the graph kept the fidelity weight it captured** | CodeFormer: on, +6.9% (the weight follows on this route); UltraMax: cannot capture |
| GFPGAN, RestoreFormer++, Restore Ultra | off, under 5% | off, under 5% |

| Rule | Where it is enforced |
|---|---|
| A graph replays captured device addresses, so a graphed session owns one `FixedIOSlot`: EVERY input and output bound to one ORT-owned device buffer for life. It is never run through any other binding | `graph_tune.FixedIOSlot`; each processor's `Run` |
| Outputs the model leaves symbolic (CodeFormer, RestoreFormer++) are sized from one plain run and stored with the verdict | `graph_tune.probe_outputs`, `decide` |
| The slot's host copies run on its own NON-BLOCKING stream. `update_inplace` / `OrtValue.numpy()` copy on the legacy default stream, which stalls every other context | `FixedIOSlot._copy` |
| The zero-copy ring (RestoreFormer++, GPEN Realistic, UltraMax) hands a graphed slot its tensor device-to-device. The output is copied out of the ORT-owned buffer, never bound into torch memory | `FixedIOSlot.run_device` |
| Capture is enabled on the LEADING GPU provider only. In a TensorRT chain the CUDA EP fallback does not capture | `graph_tune.graph_providers` |
| A graph is kept only if its output is finite and within 1e-3 of the plain output for the image AND for a changed value of every other input, and it is >= 5% faster. Under TensorRT a graph froze CodeFormer's fidelity weight (output off by 2.1 in [-1, 1], 52/255 per pixel); the check now refuses it | `graph_tune.measure`, `verdict` |
| 5%, not 3%: the 512-px GPEN networks cleared 3% single-threaded and lost throughput at 4 threads | `graph_tune.MIN_GAIN` |
| The verdict is cached under `backend_manager.cache_namespace` + provider options + model. A timing taken with under 5% VRAM free is not cached; a wrong graph is cached whatever the memory; an out-of-memory capture is not cached | `graph_tune.decide` |
| The tune uses the processor's own plain session as its plain arm where one exists, so it holds one extra session, not two | `plain_session=` in the processors |
| `ROOP_ENHANCER_GRAPH=0/1` pins every network; `ROOP_ENHANCER_GRAPH="gfpgan:0,codeformer:1"` pins some; `ROOP_GPEN256_GRAPH` still pins GPEN-256 | `graph_tune.pinned` |

Tests: `app/tests/test_graph_tune.py`. Its GPU cases drive several inputs through one captured graph and change
CodeFormer's weight inside a graph. Harnesses: `tools/bench_enhancer_graph.py` (network), `tools/ab_enhancer_graph_run.py`
(every enhancer's `Run()`, graph pinned off vs auto, one process per enhancer). RTX 3060 / 4060 hardware: not run; the
tune decides on the card.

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
