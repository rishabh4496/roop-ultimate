# P1B independent delta review (20261220T1032Z)

Reviewer: `P1BDeltaReviewerHaiku_20261220T1032Z` (writer `ClaudeCode-orchestrator`), decision **PASS_WITH_LIMITS**.

Scope: Delta re-review of two fixes made after an earlier FAIL review of the same stage: (F1) trt_quant._admitted_quant_engine_bytes now requires the source ONNX digest unconditionally and NativeTRTRunner/engine_precision_summary forward source_path from every production caller; (F2) trt_session_builder._read_model_input_shapes admits the model before any onnx.load. Not legal clearance, production model adoption, real-media inference or release certification.

A first review in this session returned FAIL on exactly F1 and F2 (and listed UNSURE items F5/F6). Both were fixed and the delta re-reviewed here. The orchestrator verified the F1 and F2 call sites independently.

## Findings
- RESOLVED: F1 and F2 fixed: source binding mandatory at trt_quant.py:785-799 with source_path forwarded by FaceSwapInsightFace.py:1454 and stage3_trt_parity_gate.py:190-191; admission precedes onnx.load at trt_session_builder.py:174-184. Tests test_trt_quant_source_binding_is_mandatory and test_read_model_input_shapes_admits_before_any_parser exist.
- CARRIED to P1C: Residual P1B limits recorded by the delta review: admission and the parser reopen the path by name (verify-to-open race); DFM uploads fail closed because the .part path is never a registry record; O_NOFOLLOW is unavailable on Windows so only the pre-open link check applies; NativeEngine reads a mutable sidecar json only to pick primary_output; trt_engine.TensorRTInferenceSession does not admit by itself (its two production callers, face_swapper.py:144 and face_enhancer.py:193, admit first).
- CARRIED to P1C: Zero STRICT_FREE production artifacts are admitted; real pinned-artifact download/smoke remains UNVERIFIED.

Unverified by this review: no pytest was run by the reviewer (the orchestrator's logs cover that). The source-digest mismatch case is covered by the pre-existing test_trt_quant_admitted_bytes_pins_source_sha256 (the reviewer did not read it).
