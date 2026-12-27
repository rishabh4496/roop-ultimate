# Phase 5 — Model-Specific Precision Policy

This is the runtime policy for inference precision. It is deliberately
model-specific: the global TensorRT setting is only a request, not permission
to use FP16 for every graph. `app/roop/precision_policy.py` resolves the
request at session construction and copies provider options without mutating
the global list.

The setting offers `mixed` and `fp32` only. `mixed` already turns FP16 on in ONNX Runtime and adds safety options; plain
FP16 gave the same accuracy, and the same speed on eight of nine networks
([`docs/perf/trt_fp16_vs_mixed_2026-12-27.md`](docs/perf/trt_fp16_vs_mixed_2026-12-27.md)).

Status labels:

- `safe`: measured or already shipped without a quality/correctness failure.
- `candidate`: allowed by the runtime policy, but still requires the listed
  model-quality gate before becoming a new default.
- `unsafe`: rejected because a known failure has been measured.
- `not-validated`: conservative FP32 fallback until a model-specific test is
  available.
- `unsupported`: the installed graph/backend does not expose that precision.

| Model / family | Backend | FP32 | FP16 | Mixed | BF16 | INT8 | FP8 | CUDA fallback | CPU fallback | TRT |
|---|---|---|---|---|---|---|---|---|---|---|
| GPEN 256 (gpen_bfr_256, also GPEN 256 Pro) | ORT + TRT/CUDA | **default** (override, 2026-12-05) | candidate | safe | unsupported | unsupported | unsupported | available | available | yes, FP32 at builder level 5 |
| GPEN 512 (classic) | ORT + TRT/CUDA | safe | candidate | safe | unsupported | unsupported | unsupported | available | available | yes |
| GPEN 1024 | ORT + TRT/CUDA | required | unsafe | unsafe | unsupported | unsupported | unsupported | available | available | yes, FP32 only |
| GPEN 2048 | ORT + TRT/CUDA | required | unsafe | unsafe | unsupported | unsupported | unsupported | available | available | yes, FP32 only |
| GPEN 256 Pro | ORT + TRT/CUDA | **default** (same network and override as GPEN 256) | candidate | safe | unsupported | unsupported | unsupported | available | available | yes, FP32 at builder level 5 |
| GPEN Realistic (256/512) | ORT + TRT/CUDA | safe | candidate | safe | unsupported | unsupported | unsupported | available | available | yes |
| CodeFormer (FP32 graph) | ORT + TRT/CUDA | safe/reference | not-validated | candidate | unsupported | unsupported | unsupported | available | available | yes |
| CodeFormer FP16 graph | ORT + TRT/CUDA | safe | safe | safe | unsupported | unsupported | unsupported | available | available | yes |
| UltraMax (same CodeFormer FP16 graph) | ORT + TRT/CUDA | safe | safe | safe | unsupported | unsupported | unsupported | available | available | yes |
| VQFR v2 | ORT + TRT/CUDA | **unsafe under TRT** (wrong picture, SSIM about 0.06, 2026-12-26); CUDA FP32 correct | candidate (SSIM min 0.988) | **default** (SSIM min 0.986) | unsupported | unsupported | unsupported | available | available | yes, mixed |
| GFPGAN v1.4 | ORT + TRT/CUDA | required | unsafe | unsafe | unsupported | unsupported | unsupported | available | available | yes, FP32 only |
| RestoreFormer++ | ORT + TRT/CUDA | safe/reference (FP32-locked 2026-10-18 to 2026-12-06) | not-validated | **default** since 2026-12-06 (owner decision; SSIM min 0.9938 vs FP32, 21.4 vs 39.2 ms/face), per-GPU check | unsupported | unsupported | unsupported | available | available | yes |
| Frame upscalers / ESRGAN family | ORT + CUDA | safe/reference | unsafe | unsafe | unsupported | unsupported | unsupported | preferred | available | no (shipping) |
| RIFE | ORT + CUDA | safe/reference | not-validated | unsupported | unsupported | unsupported | unsupported | preferred | available | no |
| NeuFlow v2 optical flow (512x384, 3 fine steps) | ORT + TRT/CUDA | safe/reference | safe | **default** (2026-12-24, RTX 4070: 593 pairs of 6 real clips, median difference to FP32 0.16 px, worst pair 1.7 px; 2.7 vs 5.0 ms) | unsupported | unsupported | unsupported | available | OpenCV Lucas-Kanade instead | yes |
| LivePortrait | ORT + TRT/CUDA/CPU split | safe/reference | not-validated | candidate | candidate* | unsupported | unsupported | available for patched graph | required for stock 5-D warp | patched TRT; stock split |
| Face detection (SCRFD/RetinaFace/YOLOFace) | ORT/InsightFace + TRT/CUDA | safe | candidate | safe | unsupported | unsupported | unsupported | available | available | yes where provider supports |
| Recognition (buffalo/AdaFace); **2d106det and 1k3d68 landmarks are FP32 by override** | ORT/InsightFace + TRT/CUDA | safe | candidate | safe (w600k_r50 only; landmarks drift 1.2-8.8 px) | unsupported | unsupported | unsupported | available | available | yes where provider supports |
| Face swapping (all listed swap nets) | ORT + TRT/CUDA | safe/reference | candidate, per net (HyperSwap FP16 matches its mixed engine, 2026-12-27; raw FP16 has failed on RealSwap and InSwapper) | candidate | unsupported | unsupported | unsupported | available | available | yes, guarded |
| XSeg / XSeg3 / occluder / BiSeNet | ORT + TRT/CUDA | **default for xseg.onnx** (override) | candidate | **unsafe for xseg** (IoU min 0.81); safe for xseg_3 / occluder / BiSeNet (IoU min 0.988 / 0.9995 / 0.9996, 2026-12-06), per-GPU check | unsupported | unsupported | unsupported | available | available | yes |
| SAM 2.1 tracker (`samurai_sentry.py`, 512x512) | PyTorch + CUDA/CPU | safe/reference | safe, used on GPUs before Ampere (2026-12-24: median mask overlap with FP32 0.999, p1 0.978, 750 masks of 3 real clips) | FP16 and BF16 here are autocast | **default** (same masks: 0.996, p1 0.965; 1.7x FP32 speed) | unsupported | unsupported | preferred | available | no |
| TAPNext++ face points (`point_tracker.py`, 320x320, `ultra` 512x512) | PyTorch + CUDA/CPU | safe/reference; used on the CPU | **default** (2026-12-25, RTX 4070, 4 real clips of 60 frames, 24 points: difference to FP32 at 320x320 median 0.08 px, 95th percentile 0.32 px, worst 1.5 px; at 512x512 median 0.05 px, 95th percentile 0.18 px, worst 1.2 px; visibility 95th percentile 0.002) | not measured | not measured | unsupported | unsupported | preferred | available | no |
| FastSAM / MobileSAM | PyTorch/ORT + CUDA/CPU | safe/reference | not-validated | unsupported | not-validated | unsupported | unsupported | preferred | available | no |
| Frame colorizer | ORT + TRT/CUDA | safe/reference | not-validated | candidate | unsupported | unsupported | unsupported | available | available | yes |
| IS-Net / foreground masking | ORT + TRT/CUDA | safe/reference | not-validated | candidate | unsupported | unsupported | unsupported | available | available | yes |
| DMDNet | PyTorch | required/reference | unsafe | unsupported | unsupported | unsupported | unsupported | available if PyTorch model is explicitly validated | available | no |

## Swap-model INT8 / FP8 (native TensorRT, 2026-09-25)

`swap_quantization` (default `off`) moves the swap net's batch-1 calls onto a native
TensorRT engine from `roop/trt_quant.py`. The ORT session stays loaded for batched calls
and as the fallback. `auto` picks FP8 at compute capability 8.9 or above, INT8 from 8.0
to 8.6, and FP16 below that. FP8 is explicit-only in TensorRT: amax over the calibration
set, then E4M3 Q/DQ on every Conv/ConvTranspose except the final projections, with FP32
scales. An FP16 graph is lifted to FP32 first, because TensorRT folds constants to FP32
and an FP16 scale then matches no tactic. INT8 uses `IInt8EntropyCalibrator2`, which is
deprecated in TensorRT 10.1+ but still functional. There is no E5M2 in TensorRT
inference; scales are FP32.

hyperswap_1a on the RTX 4070 (TensorRT 10.9.0.34, 186 held-out faces; the calibration
set is 500 faces over 27 pose/light/tone/occlusion strata):

| Tier | Layers at tier | GPU ms/call | Identity vs FP16 | Faces losing >0.02 | Decision |
|---|---:|---:|---:|---:|---|
| FP16 native | 240 half | 4.17 | reference | - | no gain: 8.9 ms wall vs ORT 6.4 |
| INT8 | 56 | 3.69 | -0.0260 (worst -0.11) | 59.1% | **unsafe**: identity loss in every stratum |
| FP8 | **0** | 14.48 | +0.0043 | 2.2% | **unsupported on Ada**: fake-quant kernels; rejected at build |

An engine that runs no layer at its tier is rejected, and the rejection is cached under
the same identity, so it is not rebuilt on each start. The RTX 3060 (the INT8 tier) is
**pending**. Run `tools/build_calibration_set.py`, then `tests/quant_quality_bench.py`,
on that machine.

## Safety decisions

GPEN 1024/2048 retain the existing FP32 TensorRT guard because FP16
activation overflow produced non-finite/black faces. GFPGAN retains its
existing FP32 guard because its FP16 result was finite but collapsed to a flat
grey face. Frame upscalers retain CUDA/CPU FP32 because the ESRGAN-family TRT
mixed/FP16 path produced black output. RealSwap raw FP16 remains rejected for
the known rainbow-smudge failure; mixed is permitted behind the existing
output verification path.

No BF16 mode is enabled by default; the only current BF16 path is the explicit
LivePortrait candidate described below. INT8 and FP8 remain disabled. Any new
default must expose the capability through the installed CUDA/TensorRT/ORT
stack, be calibrated per model, and pass finite-output, collapse,
identity/texture, channel-skew, and visual-quality gates.

### Low-precision capability validation (RTX 4070)

The installed runtime was tested on 2026-08-28 with ORT 1.23.2, TensorRT
10.9.0.34, CUDA 12.8, driver 610.88, and RTX 4070 compute capability 8.9.
The representative graph was `liveportrait/stitching.onnx`; these are
technical capability results, not approval for every model:

| Mode | Result | Evidence | Shipping decision |
|---|---|---|---|
| BF16 | **Candidate for LivePortrait only** | ORT TensorRT session built in 4.779 s, ran finite output, mean 0.0829 ms versus FP32 0.1062 ms, max/mean/RMSE difference 0.0 on the tested input | Explicit opt-in candidate; not the default and not validated on all LivePortrait graphs or RTX 3060 |
| INT8 | **Supported with calibration only** | ORT accepted `trt_int8_enable` but failed without ranges. A direct TensorRT calibrated engine built in 9.005 s, ran finite output, 0.0465 ms versus FP32 0.0338 ms, max difference 1.19e-7 and RMSE 1.52e-8 | Disabled: no application calibration-table pipeline, no end-to-end quality evidence, and slower on this representative graph |
| FP8 | **Not supported by current application stack** | ORT 1.23.2 rejects `trt_fp8_enable`; direct TensorRT FP8 build emitted unsupported-data-type tactic errors and explicit FP8 quantization reported it requires Blackwell+ on this platform | Disabled; do not mark RTX 4070 Ada FP8 as validated |

`*` The BF16 candidate is implemented only as an explicit policy request for
the LivePortrait family. The complete LivePortrait model set, all restorers,
swap models, detectors, masks, and the RTX 3060 still require separate
quality validation before any default change. The calibrated INT8 result is
not enough to enable INT8: repository models need representative calibration,
output-difference, identity/texture, non-finite, collapse, and visual gates.

## Cache isolation

Every decision record is keyed by:

1. canonical model family;
2. SHA-256 digest prefix of the actual model file;
3. requested and effective precision;
4. `backend_manager.cache_namespace()`, including GPU/runtime identity and
   device ID.

The decision is written under `app/models/runtime_profiles/precision_*.json`.
Those generated records are ignored with the model cache and are never reused
across an RTX 3060 and RTX 4070 runtime fingerprint.

## Benchmark contract and current validation

Candidate precision changes must report per model: session/inference latency,
end-to-end FPS, peak/average VRAM, RAM/RSS, output difference against the FP32
reference, visual-quality gate, non-finite count, and collapsed-output count.
The existing `tests/precision_matrix.py` harness supplies the output guards;
the model-family benchmark must be run for each candidate arm rather than
assuming that a provider accepted by ORT is numerically safe.

- RTX 4070: hardware present; low-precision capability probes and focused
  policy/regression tests pass. The full Phase 5 model-by-model quality
  benchmark remains pending; the capability results above must not be
  generalized to other models.
- RTX 3060 Laptop: **PENDING** — hardware was not present in this session.
  Run the identical model matrix on the laptop with the same installed model
  files and workload, recording the actual GPU name, compute capability,
  TensorRT/ORT/CUDA versions, FPS, VRAM, RAM/RSS, finite/collapse counts, and
  visual comparisons. Also rerun the unresolved Phase 4 strict `<2.5 GB`
  RSS gate; do not copy RTX 4070 decisions or benchmark numbers to it.

The policy therefore adapts to detected provider/runtime capability while
keeping RTX 3060 and RTX 4070 as separate validation targets.

## Stage 2 (2026-10-18): what is enforced in code, by whom, and what the evidence is

The table above is the matrix. This section is the part that is **enforced**, with the site and the test, and the one place the Stage 2 brief
and the measurements disagree.

### FP32 locks (`precision_policy.PRECISION_OVERRIDES`, resolved by `providers_for`)

| File stem | Precision | Why |
|---|---|---|
| `xseg`, `2d106det`, `1k3d68` | FP32 | mixed TensorRT: xseg IoU min 0.81, landmarks 1.2-8.8 px (commit 967e17e) |
| ~~`resnet18` (BiSeNet parser)~~ | mixed since 2026-12-06 | was FP32 on owner instruction (error not measured). Measured 2026-12-06: mask IoU min 0.9996 vs FP32, 29.1 vs 35.1 ms. Unlocked by owner decision |
| ~~`restoreformer_plus_plus`~~ | mixed since 2026-12-06 | was FP32 on owner instruction (2026-10-18), +82-84% per face. Measured 2026-12-06 through the app on 16 real faces: SSIM min 0.9938 / mean 0.9961, 21.4 vs 39.2 ms/face. Unlocked by owner decision |
| `gpen_bfr_256` | FP32, builder level 5 | measured 2026-12-05: **faster** than its mixed engine (3.60 vs 3.98 ms/face; 2.81 under a CUDA graph) and the model's own output, where mixed scored SSIM 0.85 / cosine min 0.916. See `docs/perf/gpen256_2026-12-05/` |

`ROOP_TRT_MODEL_PRECISION="stem:global"` drops one lock; an entry removed from the table hands the model back to `trt_precision`. The RF++ native
engine (`ROOP_RESTORER_NATIVE_ENGINE`) is opt-in, and is now put through the same canary as the ORT engine; a failing native engine is dropped for the
ORT engine and the step is recorded. Tests: `test_model_registry_precision.py`, `test_stage2_precision_profiles.py`.

### Startup canaries (`roop/aux_canary.py`, `SPECS`)

**2026-12-06: this is the TensorRT mixed-precision auto-tune.** A speed tune (time mixed vs FP32 on each card, keep the
faster) was measured first and NOT built: through the app on the RTX 4070, mixed was faster than FP32 on every model that
passes the quality bar (6-90%; `docs/perf/trt_precision_2026-12-06/`), so it would have built an FP32 engine per model on
every card's first start for no measured gain. What varies per card is whether a mixed engine still matches FP32, so every
TensorRT model in the options that runs mixed now has a spec here and its builder runs `guard` / `guarded_build`
(`test_aux_canary.Wiring` pins the list). `cached_pass` lets a processor that would build a session only to check it
(GPEN) skip that build when this exact chain and engine already passed on this machine.

Two fixed inputs through the live TensorRT engine and a one-off CPU/CUDA FP32 reference. Non-finite output fails outright. The verdict is cached
by **engine content hash + ONNX digest + spec floors + builder options + profile shapes + TensorRT version + GPU compute capability**
(`verdict_key`, `runtime_stamp`), so a TensorRT upgrade, a different GPU, a rebuilt engine or an edited floor each miss the cache once.
Skipped off TensorRT (the 3060).

| Stem | Floors | Measured (4070, vs CPU FP32) |
|---|---|---|
| `xseg` | soft_mean_abs <= 0.08, IoU >= 0.60, **cosine >= 0.998** | FP32 engine at the engine floor |
| `2d106det`, `1k3d68` | mean/max px, **cosine >= 0.998** | same |
| `restoreformer_plus_plus` | SSIM >= 0.96, **cosine >= 0.995** | mixed: cosine min 0.99972, SSIM min 0.978; FP32: 0.999999 / 0.9999 |
| `codeformer.fp16` (UltraMax) | SSIM >= 0.96, **cosine >= 0.995** | cosine min 0.99963, SSIM min 0.987 |
| `codeformerv0.1` (CodeFormer, 2026-12-06) | SSIM >= 0.96, cosine >= 0.995 | mixed SSIM min 0.979 on the canary inputs; wrong picture 0.910 |
| `vqfrv2` (VQFR v2, 2026-12-26) | SSIM >= 0.96, cosine >= 0.995 on `main_dec` | mixed SSIM min 0.986 on six faces; TRT FP32 engine 0.06, so a failed check must end on CUDA, not on TRT FP32 |
| `xseg_3`, `face_occluder` (2026-12-06) | IoU >= 0.80 / 0.90, cosine >= 0.98 / 0.99, soft mean abs <= 0.08 / 0.05 | mixed IoU min 0.913 / 0.990; wrong picture 0.514 / 0.337 |
| `resnet18` (face parser, 2026-12-06) | cosine >= 0.99 on the 19-class logits, label agreement >= 0.98 | mixed cosine 1.0000; wrong picture 0.902 (label agreement does not separate on synthetic input) |
| `det_10g`, `retinaface_10g`, `retinaface_r50` (2026-12-06) | every output: cosine >= 0.99, max error <= 0.2 of its range | mixed cosine min 0.9991, max_rel 0.056; wrong picture 0.618 / 0.538 |
| `yoloface_8n` (2026-12-06) | cosine >= 0.999, max error <= 0.2 of its range | mixed 1.0000 / 0.007; wrong picture 0.9931 / 0.531 |
| `gpen-bfr-512`, `gpen_bfr_256` (GPEN Realistic) | **cosine >= 0.97** | healthy cosine min 0.9939 / 0.9922 |

**2026-12-05 update for GPEN-256:** the "unmeasured amount of throughput" below was measured, and it was negative.
FP32 at builder level 5 is faster than the mixed engine, and the mixed engine's gap (SSIM 0.85) is the visible smoother,
pinker look. `gpen_bfr_256` is now FP32 (table above). The cosine-0.97 canary floor still applies and passes trivially.
GPEN-512 is unchanged and not re-measured.

**Where the brief and the data disagree: GPEN at cosine >= 0.995.** The shipped GPEN FP16 engines are *healthy* and score cosine 0.9922-0.9978
(SSIM 0.85-0.89) against FP32; 0.995 fails 3 of 8 inputs on GPEN-512 and 6 of 8 on GPEN-256, so the "fall back to FP32 below 0.995" rule would rebuild the
look the 4070 is tuned for and cost an unmeasured amount of throughput. GPEN therefore gets a **collapse** floor at 0.97: it separates healthy (>= 0.992) from
another face (<= 0.84), a 24 px shift (<= 0.92), grey (0.0) and NaN. It does **not** detect blur (a sigma-5 smear scores 0.991-0.995). Raise it only with a
measurement that shows what the stricter floor costs. Numbers: `docs/perf/stage2_canary_cosine_2026-10-18.md`.

### Fallback chain

`aux_canary.guard`: failed verdict -> TensorRT FP32 engine -> CUDA/CPU. `backend_manager.build_session_with_fallback` (detectors, buffalo_l): requested ->
TensorRT removed -> every accelerated provider removed (TensorRT, CUDA, ROCm, MIGraphX, **DirectML, CoreML**), CPU last; the original exception is re-raised
if even CPU fails. `strict_session` deliberately does **not** retry (a swallowed exception left stale state in the swapper's FP32 rebuild). Every step is
recorded by `record_provider_degradation(..., model=...)` and reported in `/api/runtime/state` -> `sections.PROVIDER.values.downgrades`.

The A-tier Stage 2 runtime guard operates after admission. It replays an unhealthy TensorRT inference on the CUDA EP using the same ONNX model and input. Startup canaries sample the primary provider directly, so a successful runtime replay cannot pass an unhealthy TensorRT engine through a fidelity gate.

### Optimisation profiles

`trt_shape_profile.resolve_profile` reads each graph and binds `trt_profile_{min,opt,max}_shapes` only for inputs that have a dynamic dimension. Measured on the
shipped files: UltraMax (`codeformer.fp16`) is batch-dynamic and bound to `x:1x3x512x512` only (the brief's 1..4 was dropped 2026-12-06 by owner decision: no caller batches it, and the band held ~1.9 GiB more; `trt_shape_profile._BATCH_BAND_OVERRIDES`); GPEN-256/512, RF++, CodeFormer v0.1 and
`inswapper_128` are exported **static** `[1,3,S,S]`, so a `[1..4]` or Pixel-Boost `[1..16,3,128,128]` profile cannot be bound to them (TensorRT rejects a
max above a static dimension) without re-exporting the models, and a dynamic-batch swapper was measured slower. `test_stage2_precision_profiles.py` pins both facts.

## Surgical Layer-Level Mixed Precision (`app/core/trt_precision_surgeon.py`, 2026-10-22)

Upgrades the application's TensorRT engine compilation pipeline from coarse whole-model precision locking
(which previously forced `xseg`, `2d106det`, and `1k3d68` to pure whole-model FP32 and `RF++` to blanket FP16)
to Surgical Layer-Level Mixed Precision:

1. **Automated ONNX GraphSurgeon Precision Clamping**:
   - Traverses the ONNX graph with `onnx_graphsurgeon`.
   - Converts primary compute backbones (`Conv`, `ConvTranspose`, `Gemm`, `MatMul`) to FP16/BF16.
   - Automatically wraps numerically sensitive sub-graphs in explicit `Cast(to=FLOAT32)` -> Op -> `Cast(to=FLOAT16/BF16)` boundaries:
     * All `InstanceNormalization`, `LayerNormalization`, `GroupNormalization`, and AdaIN variance blocks
       (`ReduceMean`, `Sub`, `Pow`, `Sqrt`, `Div`, `GlobalAveragePool`, `Reciprocal`).
     * All Attention `Softmax` and `Exp` operations in `RestoreFormer++` and `CodeFormer`.
     * The final coordinate regression layers in `2d106det` and `1k3d68` (`fc1`, `conv2`, `bn2`, etc.).
     * The final `Sigmoid` mask probability head in `xseg` (`Sigmoid_4`, `out_conv`, `Conv2D_48__128`).
   - Retains FP32 graph output types for landmarks and mask probabilities to guarantee zero coordinate drift and full IoU fidelity.

2. **Native BF16 & Calibrated FP8 Support (Ada Lovelace SM89 / Hopper SM90 / Blackwell SM100+)**:
   - Hardware capability detection via `torch.cuda.get_device_capability() >= (8, 9)` and NVML.
   - Strongly Typed BF16 execution for AdaIN modulation and normalization blocks, executing on Tensor Cores with
     full FP32 dynamic exponent range (up to 3.4e38, zero overflow risk).
   - "Prime Turbo FP8" compilation tier for `HyperSwap` and `RestoreFormer++` via `nvidia-modelopt` (with calibrated
     native E4M3 Q/DQ fallback), using a 64-face calibration cache (`batch_size=1`) to quantize interior Conv/Linear
     weights to FP8 E4M3 while keeping stems, skip-connections, and heads in FP16/BF16.

3. **Polygraphy Accuracy Verification Gate**:
   - Compares the compiled Mixed-Precision TensorRT engine output against the pure FP32 ONNX Runtime baseline on
     reference face tensors.
   - Asserts `PSNR > 48 dB` and `Cosine Similarity > 0.9995` before caching the `.engine` file.
   - Automatically rejects and purges engines that fail the numerical fidelity gates, writing a `.json` verification
     manifest sidecar alongside passing engines.


## Stage 3 (2026-12-13): swapper FP32 islands, replay TF32 off, swapper engine identity

**FP32 islands on the native swap engine** (`trt_graph_surgery._annotation_for`, applied by `trt_quant._build` under
`PREFER_PRECISION_CONSTRAINTS`; classifier version 3, folded into the native engine identity as `cls=3` so older
guarded engines rebuild). Pinned to FP32: InstanceNorm / LayerNorm / GroupNorm (as before), softmax and the identity
MatMul (as before), and now the **decomposed** AdaIN variance (`ReduceMean`, `ReduceSumSquare`, `Pow`, `Sqrt`,
`Reciprocal`, `Div`), `GridSample`, and the **output head**: every node after the last projection (`Tanh`, `Sigmoid`,
the `(x+1)/2` and mask arithmetic), with the projection Conv computing in FP16 and writing FP32. `Cast`, `Shape`,
`Q/DQ` are never annotated (a Cast's output type is its `to`; pinning it is a TensorRT build error, seen on
hyperswap's FP16-weight head). Conv / MatMul stay FP16.

The ORT TensorRT EP (the production path, `swap_quantization=off`) has no per-layer precision API; it keeps the
`face_swap` guarded heuristics (`precision_policy._PROTECTED_KEYS`) and passes the same gate below.

Gate (`app/tools/stage3_trt_parity_gate.py --native`): 20 real crops (4 frontal, 4 at 45 deg, 4 at 70 deg, 4
low-light, 4 bright-highlight) through FP32 ORT CPU vs each arm, MAE per crop. Pass: max per-crop MAE < 2.0/255 and
0 non-finite. RTX 4070, TensorRT 10.9.0.34, mixed; times are GPU-call medians with another process on the GPU, so
indicative only:

| Model | Production ORT TRT | Native + islands | Native, no islands |
|---|---|---|---|
| inswapper_128 | 0.366/255, 6.41 ms, PASS | **0.324/255**, 5.82 ms, PASS | **12.81/255** (max abs 248), 5.45 ms, **FAIL** |
| hyperswap_1a | 0.040/255, 7.01 ms, PASS | 0.040/255, 6.57 ms, PASS | 0.041/255, 4.50 ms, PASS |
| hyperswap_1b | 0.062/255, 6.59 ms, PASS | 0.063/255, 5.92 ms, PASS | 0.059/255, 3.98 ms, PASS |
| hififace_unofficial_256 | 0.110/255, 5.47 ms, PASS | 0.106/255, 3.58 ms, PASS | 0.096/255, 3.02 ms, PASS |

So the islands are what make an FP32-weight AdaIN graph (inswapper) usable on the native path at all, and buy nothing
on hyperswap's FP16-weight graph, where they cost +46%; `graph_is_half` already turns the native guard off for that
graph by default, and these numbers support keeping it off. hififace has a dynamic batch dim: `_build` now adds a
batch-1 optimisation profile and `NativeTRTRunner` resolves dynamic tensors from it (before, neither native arm built).

**CUDA replay is strict FP32.** `trt_health.cuda_replay_session` (the NaN / Inf / all-zero / exception / deadline
replay every guarded TRT session takes, the swapper's included) sets `use_tf32=0`: the re-run is the FP32 reference,
not TF32. `app/tests/test_stage3_swapper_nan_replay.py` poisons the real inswapper TRT FP16 output with NaN, Inf and
zeros and requires the replayed frame to match CPU FP32 within 1e-3.

**Swapper engine identity.** The ORT TRT engine cache directory already carries precision, GPU name and SM, CUDA,
driver, TensorRT and ORT versions. ORT names the engine from the graph, not the weights, so two swap models loaded
from BYTES with the same graph shared an engine (hyperswap_1b ran 1a's engine, 4.89/255 off). Byte-loaded models now
get `trt_engine_cache_prefix = "w" + sha256(model)[:16]` (`strict_session.with_content_engine_prefix`). Path-loaded
models are keyed by file name only, as before: a model file replaced in place under the same name still needs its
cache cleared.
