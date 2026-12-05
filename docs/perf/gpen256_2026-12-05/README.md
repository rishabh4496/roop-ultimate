# GPEN 256 / GPEN 256 Pro speed (2026-12-05, RTX 4070)

Both enhancers run one network, `gpen_bfr_256.onnx`. What changed, on a measurement:

1. **FP32 instead of FP16 "mixed"** (`precision_policy.PRECISION_OVERRIDES['gpen_bfr_256']`).
2. **TensorRT builder level 5 instead of 3** (`precision_policy.BUILD_OVERRIDES['gpen_bfr_256']`). The build takes ~2.5 min,
   once per GPU and driver. GPEN 256 Pro now asks for the `gpen_256` key, so one engine serves both enhancers.
3. **A CUDA graph over fixed device I/O, kept only if this GPU's one-time auto-tune measures it faster and correct**
   (`roop/processors/graph_tune.py`, which since 2026-12-05 serves every enhancer; the verdict is cached in `app/models/runtime_profiles/gpen256_graph_*.json`;
   `ROOP_GPEN256_GRAPH=0/1` pins it).

## Network alone (`tools/bench_gpen256_network.py`, GPU-resident I/O, 32 real faces, interleaved rounds)

| arm | ms/face | vs the FP32 model |
|---|---:|---|
| TensorRT, shipped (FP16 mixed, level 3) | 3.98 | SSIM 0.850, cosine min 0.916 |
| TensorRT FP32, level 3 | 4.33 | SSIM 0.9999 |
| TensorRT FP16 mixed, level 5 | 3.27 | SSIM 0.85 in one build, FP32-faithful in another |
| TensorRT FP32, level 5 | 3.60 | SSIM 0.9998 |
| **TensorRT FP32, level 5 + CUDA graph** | **2.81** | SSIM 0.9998 |
| CUDA EP FP32 (the RTX 3060 path) | 9.42 | reference |
| **CUDA EP FP32 + CUDA graph** | **7.72** | bit-identical |
| CUDA EP, FP16 weights | 9.34 | SSIM 0.85, and not faster (rejected) |
| CUDA EP, cuDNN EXHAUSTIVE | 9.44 | no change (rejected) |
| CUDA EP, FP16 + prefer_nhwc | 20.55 | rejected |

`net3.json` (precision x level), `net4.json` (CUDA EP), `net5.json` (graph). Absolute numbers move between processes with
desktop load (the shipped arm read 2.85, 3.93 and 3.98 in three runs); compare arms within one file.

**The FP16 output is the "plastic GPEN" look.** `look_fp32_vs_fp16.jpg`: input | CUDA FP32 | shipped FP16 engine | a level-5
FP16 engine. The FP16 columns are smoother and pinker. That cast was attributed to GPEN itself (the reason for GPEN 256 Pro's
`_keep_source_colour`). The RTX 3060 (CUDA EP, FP32) already produced the FP32 output; now both machines do. A FP16 level-5
build is the fastest arm, but TensorRT picks FP16 or FP32 tactics by timing, and two builds of the same configuration gave
the two different looks. That is why FP32 was chosen.

**Not possible:** batching. The export bakes batch 1 into its modulated-conv reshapes (`Reshape [4,4] -> [4,1,4,4]`), so a
batch-relaxed copy fails to build. It would need a re-export.

## Whole `Run()`, shipped vs new, one process, interleaved (`tools/ab_gpen256_run.py`, 6 rounds)

| | shipped | new | |
|---|---:|---:|---|
| GPEN 256, 1 thread | 6.77 ms | 5.43 ms | -20%, 6/6 rounds |
| GPEN 256, 8 threads | 178 faces/s | 347 faces/s | +95%, 6/6 rounds |
| GPEN 256 Pro, 1 thread | 13.04 ms | 11.80 ms | -9.5%, 5/6 rounds (1 tie) |
| GPEN 256 Pro, 8 threads | 150 faces/s | 240 faces/s | +60%, 6/6 rounds |

`ab_gpen.json`, `ab_pro.json`. The mean absolute difference new vs shipped is 7.2 (GPEN 256) and 2.4 (Pro, whose colour
transfer and frequency split absorb most of it) levels of 255: the precision change, by design.

## Render (`app/tests/ab_enhancers_render.py`, s7.mp4, 600 frames, user config, 20 threads): INCOMPLETE

Claude Code stopped the run for low system memory after the first half (A..Z). The Z..A half never ran, so these four
arms are **not counterbalanced and are not an acceptance result** (`render_ab.json`):

| arm | render fps | swap-stage fps | swapped |
|---|---:|---:|---|
| GPEN 256, shipped | 7.72 | 24.48 | 483 / 533 |
| GPEN 256, new | 9.58 | 26.97 | 483 / 533 |
| GPEN 256 Pro, shipped | 7.41 | 14.58 | 483 / 533 |
| GPEN 256 Pro, new | 7.53 | 15.02 | 483 / 533 |

Each arm's log proves its configuration ran (`[GPEN 256] engine: TensorrtExecutionProvider precision=fp32 cuda_graph=on
contexts=2` against `precision=mixed cuda_graph=off`) and the swap counts are identical. Still to run: the full
counterbalanced A/B with a null control.

## A first start on a new machine, simulated (`tools/sim_gpen256_new_device.py`, RTX 4070)

The tune cache was redirected to an empty folder, so both enhancers started as on a card that had never run them. Each
route ran 32 real faces, comparing the graph pinned off against the auto-tune:

| | CUDA EP (the RTX 3060 route) | TensorRT (the RTX 4060 route) |
|---|---|---|
| tune on first start | ran: graph 7.89 vs plain 9.20 ms, kept | ran: graph 3.12 vs plain 3.73 ms, kept |
| auto vs plain output | identical (max 0 of 255) | identical (max 0 of 255) |
| GPEN 256 `Run()` per face | 10.36 -> 9.33 ms | 4.96 -> 4.35 ms |
| GPEN 256 Pro `Run()` per face | 12.62 -> 11.47 ms | 7.50 -> 7.05 ms |
| next start | read the saved verdict, no measurement | same |

GPEN 256 Pro reuses GPEN 256's verdict: same network, same provider chain, same identity. The verdict is keyed on GPU
name, compute capability, driver, CUDA, TensorRT and ORT versions, so another card or a driver update measures again.
Delete `app/models/runtime_profiles/gpen256_graph_*.json` to re-measure on the same machine, for example if the first
start ran while the GPU was busy. The FP32 / level-5 choice is NOT tuned per card. It is a fixed policy entry,
measured on the 4070 only.

## Not measured

- **RTX 3060 and RTX 4060: not run.** On the 3060 (CUDA EP; TensorRT is not admitted below 7 GB) the precision and level
  entries are inert. The graph is decided by the auto-tune on that card. On a 4060 (8 GB, TensorRT) the level-5 FP32 engine
  is built and tuned on that card, and its graph verdict is its own.
- **Context count:** in isolation 4 contexts beat 1 by ~40% on throughput, but a render asks the enhancer for ~10-25
  faces/s against a capacity of ~280+. A context auto-tune was therefore not built without a render showing it pays.
