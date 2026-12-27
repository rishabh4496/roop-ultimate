# TensorRT: plain FP16 against mixed (2026-12-27)

Question: why does the precision setting offer `mixed` and `fp32` but no `fp16`, and would `fp16` be different?

ONNX Runtime has one switch, `trt_fp16_enable`, and it is on for both. `mixed` adds three options to it: LayerNorm
stays FP32, engines build one after another, and builder heuristics. So `mixed` already is FP16 with safety options.

RTX 4070, driver 621.47, TensorRT 10.9.0.34, CUDA graphs off, batch 1, synthetic inputs, one engine build per arm, the
three arms interleaved in one process with nothing else on the GPU. Times are medians in ms per call. Cosine is the
lowest value against an FP32 reference that does not use TensorRT.

| Network | mixed ms | FP16 ms | FP32 ms | mixed cosine | FP16 cosine | FP32 cosine |
|---|---|---|---|---|---|---|
| `w600k_r50` | 1.61 | 1.56 | 2.27 | 0.99994 | 0.99997 | 1.00000 |
| `yoloface_8n` | 1.90 | 1.96 | 2.55 | 1.00000 | 1.00000 | 1.00000 |
| `resnet18` | 6.36 | 6.41 | 7.40 | 1.00000 | 1.00000 | 1.00000 |
| `face_occluder` | 2.59 | 2.68 | 3.20 | 0.99984 | 0.99986 | 1.00000 |
| `hyperswap_1a_256` | 5.89 | 5.15 | 7.21 | 1.00000 | 1.00000 | 1.00000 |
| `retinaface_r50` | 4.11 | 4.16 | 7.46 | 0.99954 | 0.99955 | 0.99999 |
| `gpen-bfr-512` | 18.41 | 18.73 | 32.64 | 0.99519 | 0.99519 | 1.00000 |
| `vqfrv2` | 41.79 | 41.84 | 77.05 | 0.99954 | 0.99978 | -0.13442 |
| `restoreformer_plus_plus` | 22.13 | 22.24 | 38.51 | 0.99986 | 0.99970 | 1.00000 |

- FP16 and mixed are within 4% of each other on eight networks, with equal accuracy.
- `hyperswap_1a_256` was about 13% faster in FP16. That is one build, and builds of the same network differ, so it is a
  lead and not a result. `swap_canary` has already seen a swap engine built without the heuristics paint a wrong face.
- FP32 is 16 to 84% slower than mixed.
- `vqfrv2` paints a wrong picture as a TensorRT FP32 engine, which the policy already records.
- Not measured: `det_10g`, `inswapper_128`, `xseg_3`, `codeformer.fp16`. No real faces and no full render were timed.

Decision: no FP16 button. The setting now says that mixed includes FP16.
