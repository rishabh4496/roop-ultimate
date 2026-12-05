# TensorRT mixed precision: measured per model, checked per GPU (2026-12-06, RTX 4070)

## What was asked, what was built

The request was a per-GPU auto-tune of TensorRT mixed precision for every model in the options. A speed tune (time
mixed vs FP32 on each card, keep the faster) was **measured first and not built**: on this card mixed was faster on every
model that passes the quality bar, so the tune would build an extra FP32 engine per model on every first start for no
measured gain. What does vary per card is whether a mixed engine still matches FP32, so the per-GPU **quality check**
(`roop/aux_canary.py`) now covers every TensorRT model in the options that runs mixed. A card whose mixed engine diverges
rebuilds that model on its TensorRT FP32 engine by itself. Owner decisions taken on these numbers: GPEN 512 stays mixed,
RestoreFormer++ and the face parser leave their FP32 locks.

## 1. Mixed vs FP32 through the app (`matrix_rtx4070.json`)

`tools/bench_trt_precision_matrix.py`: each app object built twice in one process, `ROOP_TRT_MODEL_PRECISION=<stem>:mixed`
vs `:fp32`, CUDA graphs pinned off in both arms, 16 real face crops (enhancers, masks) or 24 real frames from 4 clips
(detectors), 6 interleaved rounds. Times are the app call (`Run()` / detect), one thread.

| Model | mixed ms | FP32 ms | FP32 slower by | mixed vs FP32 output |
|---|---|---|---|---|
| GPEN 512 | 22.9 | 36.9 | +61% | SSIM min 0.827, mean 0.862 (visible: smoother, pinker) |
| GPEN 256 | 5.3 | 5.7 | +8% | SSIM 0.999 (this level-5 FP16 build landed on the FP32 look; it is FP32-locked anyway) |
| CodeFormer | 26.1 | 49.5 | +90% | SSIM min 0.984, mean 0.993 |
| CodeFormer fp16 | 27.0 | 30.1 | +11% | SSIM min 0.982, mean 0.991 |
| UltraMax | 53.1 | 56.0 | +6% | SSIM min 0.995, mean 0.998 |
| RestoreFormer++ | 21.4 | 39.2 | +84% | SSIM min 0.994, mean 0.996 |
| XSeg | 4.6 | 4.5 | -2% | identical: the existing check REJECTED the mixed engine (IoU 0.89, cosine 0.993 < 0.998) and both arms ran FP32 |
| XSeg-3 | 4.0 | 4.7 | +17% | mask IoU min 0.988, mean 0.997 |
| Occluder | 3.9 | 4.6 | +17% | mask IoU min 0.9995 |
| Face parser (resnet18) | 29.1 | 35.1 | +21% | mask IoU min 0.9996 |
| SCRFD + recogniser | 19.6 | 20.9 | +7% | same 34 faces; boxes within 0.8 px, keypoints 1.0 px, embedding cosine min 0.994 |
| RetinaFace 10g | 9.8 | 11.7 | +19% | same 34 faces; boxes within 2.0 px, keypoints 3.1 px |
| RetinaFace r50 | 6.6 | 10.3 | +58% | same 35 faces; boxes within 1.1 px |
| YOLOFace | 6.8 | 7.3 | +8% | same 29 faces; boxes within 0.6 px |

Not in the table: the swappers (their own canary and `ROOP_SWAP_FP32`), GFPGAN and GPEN 1024/2048 (FP16 collapses or
overflows; forced FP32 by `fp32_trt_providers`), and the CUDA route (RTX 3060), where nothing runs TensorRT.

## 2. The check's floors (`canary_calibration_rtx4070.json`)

`tools/calibrate_aux_canary_2026_12_06.py`: the app's mixed and FP32 engines against the check's reference on the check's
own synthetic inputs, plus two broken-output controls: the output for the other input (a wrong picture) and all zeros
(a collapsed engine). Every healthy mixed and FP32 engine passes; every control fails. The floors and the margins are
in `aux_canary.SPECS` and `PRECISION_POLICY.md`. Two metrics did not separate on their own and got a second floor:
the face parser's label agreement (a wrong picture still agrees on 99.85% of pixels, so its logits' cosine decides) and
YOLOFace's cosine (box columns dominate its output: a wrong picture scores 0.993; the 0.999 floor and max error decide).

## 3. In the app

Every model started once with default settings (`[AuxCanary] <stem>: OK` for all 20 checks: GPEN 512 / 256, CodeFormer,
CodeFormer fp16, UltraMax, RestoreFormer++, XSeg, XSeg-3, occluder, face parser, SCRFD, the recogniser and landmark
nets, RetinaFace 10g / r50, YOLOFace). A second start reuses every stored verdict. Warm start, old code vs this change:
unchanged within 0.4 s for every model once GPEN skips building a session it would only check (`cached_pass`); before
that fix GPEN 512 / 256 started 5 s slower.

## 4. Render

`tools/render_graph_arm.py tensorrt G:/pinokio/roop-keep/single/s7.mp4 600 "Restoreformer++" config 20`: the config's
mask (RealityUX: XSeg, face parser, occluder), hyperswap, 20 threads, one process per arm. Old =
`ROOP_TRT_MODEL_PRECISION="restoreformer_plus_plus:fp32;resnet18:fp32"` (the FP32 locks), new = this change. Each log
confirms its arm (`precision for restoreformer_plus_plus: fp32` only in the old arms, `trt_fp16=on` for RF++ only in the
new ones); every arm swapped the same 483 / 533 faces, RF++ enhanced the same 412, no capture or cuDNN error. Job =
the app's own "Processing ... took".

| Batch | old job s | new job s | new vs old |
|---|---|---|---|
| 1 (old, new, new, old) | 42.60, 42.38 | 44.40, 43.64 | +2.5% (slower) |
| 2 (new, old, old, new); the machine was busy, wall 150 s per arm instead of 102 | 55.56, 56.03 | 53.74, 53.58 | -4.0% (faster) |

**No consistent render-level change.** RF++ is 84% faster per face on mixed, but in this render it is not the stage
that limits the job: the two batches disagree in sign and each difference is inside the other batch's spread. The gain
is per enhanced face; a render that is limited by the enhancer (more faces per frame, fewer threads, a slower card) is
where it can show, and that is not measured here. `render/*.json`.

## Not done / not verified

- No RTX 3060 / 4060 run. The 3060 does not run TensorRT, so nothing here changes it. A 4060 runs each new check once
  on first start (seconds per model; CodeFormer's CPU reference took 13 s here).
- The floors are calibrated on this card only; a card whose healthy mixed engine sits further from FP32 than the 4070's
  would fall back to FP32 (slower, never wrong).
- The check runs on synthetic inputs: it catches a collapsed or diverging engine, not a 1 px drift.
