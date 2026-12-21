# P1B independent security review — 2026-12-20 08:16 UTC

**Decision:** `PASS_WITH_LIMITS` (all six prior blocking findings closed; no production `STRICT_FREE` model admitted).

## Closed blocking findings

1. `app/roop/trt_quant.py`: `ensure_engine` and `collect_activation_amax` call `require_admitted_model_file`; `engine_precision_summary` and `NativeTRTRunner` require digest-verified bytes or an independent trusted receipt in `TRUSTED_QUANT_RECEIPTS` (empty by default).
2. `app/tools/stage3_trt_parity_gate.py:189`: passes `admitted_model_path` into `trt_quant.ensure_engine`.
3. `app/tools/stage5b_expression_gate.py:108-137`: removed `FaceAnalysis` glob over `buffalo_l/`; loads only admitted `det_10g.onnx` and `w600k_r50.onnx` via `model_zoo.get_model`.
4. `app/roop/model_integrity.py:534-540,669,805`: rejects hardlinked `.part` before unlink/skip, re-raises `_UnsafeModelPath` before `except DownloadError`, and removed invalid `registry_data=records` argument from `is_admitted_path`.
5. `face_engine/core/trt_compiler.py:427-445,657,762-763`: `TensorRTEngine` requires `engine_bytes` unless `_allow_unverified_build=True` inside `verify()`; derived `.batch.onnx` graphs require a matching trusted `graph_sha256`.
6. `app/routes_dfm.py:71-89`: `_write_upload_bounded` rejects link components, uses `O_EXCL | O_NOFOLLOW`, and formats `max_bytes` dynamically.

## Carried non-blocking limits

- `app/routes_dfm.py:106-120`: `FileExistsError` from `O_EXCL` enters the `finally:` block that removes `part` if it exists (follow-up: track `created_part`).
- `app/roop/trt_quant.py:758-786`: `_admitted_quant_engine_bytes` pins `engine_sha256` without also requiring `source_sha256` (empty default map stays fail-closed).
- `app/roop/trt_native_runner.py:119-123,150-157`: case-sensitive Windows path key and sidecar `primary_output` hint for multi-output trusted engines.
- `app/roop/trt_session_builder.py:178` / `app/verify_trt_fps.py`: metadata-only `onnx.load` before admission check.
- Zero `STRICT_FREE` production artifacts exist, so `P1B-PINNED-ARTIFACT-SMOKE` remains `UNVERIFIED`.
- Reviewer ran `py_compile` locally (passed); runtime pytest execution was verified by the orchestrator using `app/env` (pinned NumPy 1.26.4) in `P1B-safe-acquisition-tests-final-20261220T0816Z.log`, `P1B-review-fixes-focused-20261220T0816Z.log`, and `P1B-supplemental-tests-clean-np126-20261220T0814Z.log`.
