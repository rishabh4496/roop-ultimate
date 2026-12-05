# CUDA graphs for every face enhancer, auto-tuned per GPU (2026-12-05, RTX 4070, i9-14900K)

`app/roop/processors/graph_tune.py` decides once per GPU, per network and per provider chain whether a CUDA graph is
kept. The first start measures; the verdict is saved in `app/models/runtime_profiles/<network>_graph_<id>.json`. The
rules are in `CUDA_EXECUTION_POLICY.md`. This folder holds the measurements behind them.

## 1. Network alone (`tools/bench_enhancer_graph.py`): `network_trt.json`, `network_cuda.json`

App provider options, every input and output on fixed device buffers, 16 real faces, interleaved rounds. ms per call:

| Network | TensorRT plain -> graph | CUDA EP (RTX 3060 route) plain -> graph |
|---|---|---|
| GPEN-256 | 3.48 -> 2.97 (14.4%) | 8.68 -> 7.53 (13.2%) |
| GPEN-512 | 21.37 -> 19.25 (9.9%) | 63.76 -> 62.46 (2.0%, output moved 1.3e-3) |
| GFPGAN 1.4 | 28.61 -> 27.15 (5.1%) | 30.78 -> 29.60 (3.8%) |
| CodeFormer | 21.45 -> 19.74 (8.0%) | 139.27 -> 132.04 (5.2%) |
| CodeFormer fp16 | 24.82 -> 23.76 (4.3%) | cannot capture: some nodes run on the CPU |
| UltraMax (codeformer.fp16) | 24.93 -> 23.72 (4.9%) | cannot capture |
| RestoreFormer++ | 43.82 -> 42.98 (1.9%) | 130.58 -> 124.62 (4.6%) |

GPEN-1024 / 2048 are not downloaded on this machine and were not measured. Their processors are wired and the tune
decides on the machine that has them.

## 2. Every enhancer's `Run()` in the app (`tools/ab_enhancer_graph_run.py`): `app_trt/`, `app_cuda/`

Each enhancer ran in its own process (one shared process filled the 12 GB card by UltraMax and invalidated the later
rows), from an empty tune cache. A = graph pinned off, B = the auto-tune, both on the same 16 faces. `diff` is the
largest pixel difference between A and B (levels of 255).

TensorRT (`app_trt/`, taken while the bar was 3%; at today's 5% the GPEN-512 family below is OFF):

| Enhancer | tune | diff | 1 thread | 4 threads |
|---|---|---|---|---|
| GPEN 256 | on, +10.4% | 0 | +7.4% | +3.1% |
| GPEN 256 Pro | on, +10.1% | 0 | +5.0% | +17.5% |
| GPEN Realistic (512) | +3.1% (off at 5%) | 0 | +2.9% | -1.9% |
| GPEN (512) | +3.3% (off at 5%) | 0 | +2.7% | -1.5% |
| GPEN Ultimate | +3.5% (off at 5%) | 0 | +1.7% | -2.6% |
| CodeFormer | **refused: output moved 2.1 when the weight changed** | 0 | | |
| UltraMax | **refused: output moved 1.29 when the weight changed** | 0 | | |
| GFPGAN, RestoreFormer++, Restore Ultra | off, +1.5 to +1.8% | 0 | | |
| CodeFormer fp16 | not cached: VRAM full in this harness (two copies of the enhancer) | 0 | | |

CUDA EP (`app_cuda/`, bar 5%):

| Enhancer | tune | diff | 1 thread | 4 threads |
|---|---|---|---|---|
| GPEN 256 | on, +12.6% | 0 | +11.4% | +139% |
| GPEN 256 Pro | on, +13.0% | 0 | +11.8% | +91% |
| CodeFormer | on, +6.9% | 0 | +6.3% | +17% |
| GFPGAN, GPEN, GPEN Realistic, RestoreFormer++ | off, +1.8 to +4.3% | 0-1 (cuDNN picks per session; both arms plain) | | |
| CodeFormer fp16, UltraMax | capture failed, plain | 0 | | |

The thread gains on the CUDA EP are larger than the graph alone explains. The plain path copies on CUDA's legacy
default stream, which blocks every other thread's work; the graphed slot copies on its own non-blocking stream.

## 3. What the first version got wrong, and the checks that now catch it

* **A TensorRT graph froze CodeFormer's fidelity weight.** The first tune probed with the weight at 0.5 only and kept
  the graph (+7.2%). In the app the weight comes from the user's setting, and the face came out up to 52/255 off.
  The tune now changes every secondary input on both arms and requires the graph to follow.
* **The 512-px GPEN networks win single-threaded and lose at 4 threads.** The bar went from 3% to 5%.
* **The tune held three sessions at once** (the processor's, plus a plain and a graphed one). CodeFormer fp16's graphed
  TensorRT session alone added 4.6 GB. The tune now uses the processor's own session as its plain arm, and does not
  cache a timing taken with under 5% VRAM free.

## 4. The CodeFormer family on the CUDA EP was broken, independently of graphs

On the CUDA EP (the RTX 3060 route) CodeFormer, CodeFormer fp16, UltraMax and RestoreFormer++ failed on every face:
`Conv '/blocks.12/conv/Conv': Failed to initialize CUDNN Frontend (HEURISTIC_QUERY_FAILED)`. `cudnn_algo.py` exists to
probe exactly this and lower the model to `cudnn_conv_algo_search=DEFAULT`. Its saved verdict on this machine said
HEURISTIC works. That verdict was written by a process that loaded ONNX Runtime without torch, so on a different cuDNN
DLL. The app always loads torch first and runs on torch's cuDNN 9.7.1, where HEURISTIC fails. The verdict's cache key
now includes the loaded cuDNN. After the fix, on the CUDA EP: CodeFormer 143.7 ms/face, CodeFormer fp16 126.4 ms/face.
Before it, they raised on every face.

## 5. Intel CPU (`tools/smoke_enhancers_cpu.py`, i9-14900K): `cpu_smoke.json`

All 11 ONNX enhancers initialise and run on the CPU execution provider. The graph stays off everywhere, because it is
a GPU feature. Seconds per 512 face: GPEN 256 0.26, GPEN 256 Pro 0.28, GPEN / Realistic / Ultimate / GFPGAN 2.9-3.0,
RestoreFormer++ / Restore Ultra 4.9, CodeFormer 5.6, CodeFormer fp16 7.4, UltraMax 7.8.

## 6. Swap, mask and detector networks: measured, NOT wired yet (`tools/bench_model_graph.py`)

`swap_mask_detector_network_*.json`. Network alone, a graph cuts:
* HyperSwap 1a/1b/1c: 16-18% on TensorRT, 21% on the CUDA EP.
* HiFiFace: 12-14%.
* inswapper: 6%.
* XSeg / XSeg-3 / occluder: 16-33% on TensorRT. On the CUDA EP they cannot capture.
* Detectors: 8-54%.
* Landmarks: 42-69%.
* Recognition: 15%.

In absolute terms these are 0.2-1.7 ms per call, all with output identical to plain. They are upper bounds: these
processors batch, pool and run host work around the call, and the enhancer results above show threads can erase a
single-thread gain. Each needs its own wiring and A/B before it ships.

## Not run

RTX 3060 / 4060 hardware: the CUDA EP rows above are this RTX 4070 taking the 3060's route, and each card's tune
decides for itself. No render-level (600-frame) A/B of the enhancer graphs was run.
