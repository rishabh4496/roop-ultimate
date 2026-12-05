# CUDA graphs for swappers, masks and detectors; CodeFormer / UltraMax / Restore Ultra on TensorRT (2026-12-05, RTX 4070)

The rules are in `CUDA_EXECUTION_POLICY.md` ("Swapper, mask and detector networks under CUDA graphs" and the enhancer
section before it). This folder holds the measurements. Every row ran with the tune cache redirected to an empty
folder, so each is a first start on a machine that has never run the model.

## 1. Swappers, masks, detectors in the app: `app_swap_mask_detect/`

`tools/ab_swap_detect_graph_run.py --part swap|detect|mask --provider tensorrt|cuda`. One process per model. (These
ran before the render A/B below turned the swap graphs off by default; to repeat the swap rows now, pin them on in the
B arm or remove `swap_` from `graph_tune.DEFAULT_OFF_PREFIXES`.) A = graph
pinned off (`ROOP_MODEL_GRAPH=0`), B = auto. The swap runs force `ROOP_BATCH_SWAP=0` (on this 12 GB card renders batch
the swap, and the batched path is not graphed); the detector runs set `ROOP_DETECTOR_GRAPH=1`. `max_abs_diff` is the
largest output difference between A and B: 0 in every file. `single_gain` is per call on one thread; `threads_gain`
is calls/s on 4 threads.

| Model | TensorRT tune / 1 thread / 4 threads | CUDA EP 1 thread / 4 threads |
|---|---|---|
| HyperSwap 1a | +18.9% / +20.6% / +26.0% | +23.5% / +15.8% |
| HyperSwap 1b | +19.9% / +20.5% / +26.0% | +23.5% / +13.0% |
| HyperSwap 1c | +20.2% / +21.5% / +28.0% | +23.7% / +10.3% |
| HiFiFace | +14.9% / +17.9% / +10.4% | +15.8% / +13.0% |
| inswapper | +7.1% / +6.6% / +1.6% | +6.2% / +4.3% |
| Occluder | +33.2% / +23.0% / +43.3% | cannot capture (plain) |
| XSeg | +17.5% / +10.0% / +6.0% | cannot capture (plain) |
| XSeg-3 | +30.2% / +22.6% / +39.1% | cannot capture (plain) |
| Face parser | +2.5%, off | +2.0%, off |
| SCRFD bundle (det_10g + 2d106), per frame | det +16.8%, 2d106 +45.4% / +1.1% / +2.1% | +2.8% / -7.0% |
| RetinaFace 10g | +9.6% / -2.3% / **-24.4%** | +7.1% / **-26.8%** |
| RetinaFace r50 | +14.9% / +3.1% / +33.5% | +4.6% / +5.0% |
| YOLOFace 8n | +32.2% / +6.0% / +24.6% | capture failed, plain |

The detector rows are per FRAME (detect + pre/post), so a large network gain shrinks there. RetinaFace 10g loses at
4 threads on both routes, which is why detector graphs are opt-in.

**The first CUDA-EP run failed, and why.** Before `_PinnedThread`, a graphed swapper at 4 threads ran at 0-50% of
plain on the CUDA EP, with `CUDNN_FE` and `operation not permitted when stream is capturing` errors, and RetinaFace r50
crashed. ORT keeps a graph per calling thread and records it in global capture mode, so every new worker thread
re-recorded mid-run and broke the other threads' CUDA calls. Each graphed slot now runs on one dedicated thread and
records at creation. The rerun above has none of those lines in any log. The GPEN 256 / Pro / CodeFormer enhancer
graphs shipped in 470a414 had the same exposure on the CUDA route and get the same fix (`enh_*.json`: GPEN 256 +10.5%
/ +9.3%, GPEN 256 Pro +9.9% / +10.2%, CodeFormer +6.5% / +20.8% on the CUDA EP; no error lines).

## 2. CodeFormer, UltraMax, Restore Ultra on TensorRT: `codeformer_trt/`

### The fidelity weight

Both CodeFormer exports declare `w` float64. TensorRT has no float64, so ORT cast `w` outside the engine and a graph
replayed the captured cast output: 470a414's tune correctly refused both graphs (output moved 2.1 and 1.29 when `w`
changed). `processors/codeformer_w32.py` writes a copy with `w` float32 once (`models/CodeFormer/w32/`, same file
name). `tools/bench_codeformer_rf_trt.py`, 12 real faces:

* `codeformer.fp16.onnx` copy vs original: output difference 0. Graph vs plain at w = 0.9: difference 0 (it follows).
* `CodeFormerv0.1.onnx` copy: the engine rebuilt from the copy lands on different tactics (difference to the old
  engine 1.2, SSIM vs CUDA FP32 0.977 vs 0.982). Built at level 5 (below) it is 0.983. Graph vs plain at w = 0.9:
  difference 0.

### Builder level 5

| Network | level 3 | level 5 | level 5 + graph | SSIM vs CUDA FP32 (min of 12) |
|---|---|---|---|---|
| CodeFormer (FP32 tier, mixed engine) | 21.37 ms | 20.95 ms | 19.14 ms | 0.982 (L3) / 0.983 (L5) |
| RestoreFormer++ (Restore Ultra, FP32) | 39.30 ms | 39.28 ms | 38.28 ms | 0.99987 / 0.9993 |
| codeformer.fp16 | 23.4 ms (band 1/1/4) | build failed, out of memory (with the batch-16 band then; not retried) | | 0.987 |

Adopted: level 5 for `codeformerv0.1` (`precision_policy.BUILD_OVERRIDES`; ~10 min build, once per GPU and driver).
Not adopted: RestoreFormer++ (no gain; FP32 stays by owner instruction). Restore Ultra's time is the network itself:
its graph is +0.5%, under the bar, on both routes.

### The fp16 file's batch profile (CodeFormer fp16 tier and UltraMax)

`codeformer.fp16.onnx` has a dynamic batch axis, so `trt_shape_profile` gave it the generic band 1/8/16. TensorRT
tuned tactics for batch 8 and each context reserved memory for 16. Shipped on 12-05: 1/1/4 (`_BATCH_BAND_OVERRIDES`),
which kept the 1..4 batch the Stage 2 brief asked the profile to cover. **Shipped on 12-06: batch 1 only**, by owner
decision (no caller ever sends this model more than one face).

| | band 1/8/16 (before) | band 1/1/4 (12-05) | **batch 1 only (12-06)** |
|---|---|---|---|
| GPU memory after runs, primary + 2 pooled contexts | 10,758 MiB | 4,431 MiB | 2,501 MiB |
| one context (pool off) | 6,079 MiB | 2,891 MiB | |
| network per call | 26.3 ms | 23.4 ms (21.7 with the graph) | 22.3 ms |
| CodeFormer fp16 `Run()` | 30.2 ms | 28.5 ms | 27.2 ms |
| SSIM vs CUDA FP32 (min of 12) | 0.98508 | 0.98708 | 0.9851 |

(`network_codeformer_fp16_band_1_1_4.json`, `network_codeformer_fp16_batch1_profile.json`; GPU memory measured with
nvidia-smi after real runs, baseline 1.9 GiB.)

Re-measured 12-06 with the batch-1 profile shipped, one process per arm, alternated (`vram_band114_vs_batch1.json`,
`network_codeformer_fp16_batch1_shipped.json`, `app_batch1_shipped.json`):

| | band 1/1/4 | **batch 1 only** |
|---|---|---|
| GPU used, app route, primary + 2 pooled contexts (1,359 MiB before) | 4,634 MiB (both runs) | **2,694 MiB** (both runs) |
| CodeFormer fp16 `Run()`, app route | 29.2, 29.1 ms | **27.5, 27.4 ms** |
| network per call (graph) | 23.4 ms (21.7) | 22.1 ms (20.3) |
| SSIM vs CUDA FP32 (min of 12) | 0.98708 | 0.98753 |
| UltraMax `Run()` graph off -> on, one thread | 49.7 -> 47.8 ms | 50.0 -> 48.0 ms |
| UltraMax at 4 threads, graph on | 39.4 faces/s | 39.0 faces/s |

UltraMax is unchanged within noise; the gain is memory and the CodeFormer fp16 tier. The two batch-1 builds scored SSIM
0.9851 and 0.9875: which tactics a build picks moves the fp16 output slightly; both pass the 0.96 gate. The level-5 arm
of the same bench (not shipped) built in 706 s and was faster (21.1 ms, 19.0 with the graph) but scored SSIM 0.9838.

The pushed in-app A/B (`app_codeformer_fp16_batch_band.json`, `app_ultramax_batch_band.json`) ran with the card full:
CodeFormer fp16 at 442-1049 ms per face, and the tune refused on "GPU memory nearly full". That was this profile, not
the graph.

### In the app after both fixes (`app_band114_*.json`, `app_batch1profile_*.json`, `app_codeformer_l5_w32.json`, `app_restore_ultra.json`)

| Enhancer, TensorRT | tune | diff | 1 thread | 4 threads |
|---|---|---|---|---|
| CodeFormer | on, +8.8% | 0 | +7.0% (25.36 -> 23.58 ms) | +2.5% |
| UltraMax (band 1/1/4) | on, +8.9% | 0 | +4.0% (49.7 -> 47.8 ms) | +10.5% |
| UltraMax (batch-1 profile) | on, +7.1% | 0 | +3.6% | +6.1% |
| CodeFormer fp16 (batch-1 profile) | +7.0%, **off by default** | 0 | +6.1% | **-9.4%, -15.0%** (rerun) |
| Restore Ultra | off, +0.5% | 0 | | |

CodeFormer fp16's graph arm swung 34-47 faces/s round to round at 4 threads against a steady 46 plain, in both runs.
UltraMax runs the same network but hands the slot a device tensor (`run_device`); this tier copies from the host on
every call. `graph_tune.DEFAULT_OFF` keeps it off; `ROOP_ENHANCER_GRAPH=codeformer_fp16:1` turns it on.

On the CUDA EP with the float32-`w` copies (`app_cuda_*.json`): CodeFormer graph on, +6.4% per face, +20.2% at 4
threads, output identical; CodeFormer fp16 off (`DEFAULT_OFF`; plain 124 ms per face, unchanged); UltraMax cannot
capture on this route (plain, 165 ms per face, unchanged). In the fp16 file `w` now reaches float16 through float32
instead of directly from float64. For every weight 0.0000-1.0000 in steps of 0.0001 both roundings give the same
float16, so the weight the network sees is unchanged.

## 3. Render A/B

`tools/render_graph_arm.py`, `render/`. s7.mp4, 600 frames, hyperswap + the config's mask (RealityUX: XSeg, face
parser, occluder), 20 threads, RTX 4070. One process per arm, graphs pinned off
(`ROOP_ENHANCER_GRAPH=0 ROOP_MODEL_GRAPH=0`) vs auto, order off / auto / auto / off, after a warm-up arm that ran the
tunes. Every arm swapped the same faces (483 / 533 on TensorRT, 482 / 533 on the CUDA EP) and no log has a capture or
cuDNN error. Each auto arm's log names the graphs that ran (`[UltraMax] CUDA graph ON (this GPU's saved verdict)`).

"Job" is the app's own timer (`Processing ... took`); "set-up" is the rest of the harness's elapsed time: building
the processors, and for the auto arm the graph sessions and their recording.

| Config | graphs on in the auto arm | job s, off -> auto | set-up s, off -> auto |
|---|---|---|---|
| TensorRT, UltraMax (batch-1 profile) | UltraMax, XSeg, occluder | 44.44, 45.08 -> 42.56, 43.17 (**+4.4%**) | 15.0 -> 18.0 |
| TensorRT, UltraMax (band 1/1/4, shipped; mask twins through the strict factory) | UltraMax, XSeg, occluder | 44.34, 44.28 -> 43.50, 42.36 (**+3.3%**) | 15.2 -> 18.3 |
| TensorRT, GPEN 256 | GPEN 256, XSeg, occluder | 32.87, 32.82 -> 31.65, 31.69 (**+3.7%**) | 14.8 -> 16.5 |
| TensorRT, GPEN 256, `ROOP_BATCH_SWAP=0` | + HyperSwap | 32.05, 31.62 -> 31.37, 31.84 (+0.7%, noise) | 14.7 -> 18.3 |
| CUDA EP, GPEN 256 | GPEN 256 | 57.24, 57.45 -> 56.75, 57.42 (+0.5%, noise) | 9.1 -> 9.2 |

What this means:
* On TensorRT the enhancer and mask graphs make the render itself about 4% faster, and cost 1.7-2.9 s more to start.
  On this 600-frame clip the two roughly cancel (whole-job fps -0.9% / -1.7%); past ~900 frames the graphs win.
* **The swap graph gains nothing in a render** (HyperSwap alone is +21% per call) and costs ~1.9 s to start. It is
  now off by default (`graph_tune.DEFAULT_OFF_PREFIXES`); `ROOP_MODEL_GRAPH=swap_hyperswap:1` (or `=1`) turns it on.
  On a card with 10 GB or more the swap is batched and it never ran anyway.
* On the CUDA EP (the RTX 3060 route, run on this 4070) GPEN 256's graph is neutral in a render: the +10% per call did
  not reach the job. Why was not measured. It costs nothing (set-up +0.1 s) and stays on.

An earlier attempt on `double/d4.mp4` with 300 frames swapped NOTHING: auto-capture took its person from frame 320,
outside the rendered frames. Its "fps" was start-up alone and it is not used here.

## Not run

RTX 3060 / 4060 hardware. The CUDA-EP rows are this RTX 4070 taking the 3060's route; each card's tune decides for
itself. The CodeFormer level-5 build and the batch-1 fp16 engine are built on each card's first start. The CodeFormer fp16 tier's
4-thread graph loss was measured under the batch-1 profile (it stays off by default).
