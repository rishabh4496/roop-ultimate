# P1B — Content-addressed safe model and dependency acquisition

## Requalification 20261220T173922Z

The gate is lenient by the owner's choice: source edited after review is a warning. Acceptance is decided by the whole-prefix validator.

- Review `P1BReviewer_20261220_current` returned **FAIL** (quarantine race; intermittent test cleanup failure). Both were fixed: one locked `repair_artifact` used by both callers, a two-writer test, and tolerant temp cleanup.
- Re-review `P1BReviewer_20261220_fixed` returned **PASS_WITH_LIMITS**: `docs/audits/2027-v5/evidence/reviews/P1B-independent-review-20261220-fixed.json`. Its carried limits are listed in P1B.json.
- Required commands rerun for this receipt: `docs/audits/2027-v5/evidence/logs/P1B-safe-acquisition-tests-20261220T173922Z.log`, `docs/audits/2027-v5/evidence/logs/P1B-compileall-20261220T173922Z.log`.
- The 20261220 fixed review covers acquisition, admission, quarantine, TLS and the required commands. Loader, UI and CI files in the P1B path list edited after the 1057Z review have not been re-reviewed.
- `P1B-PINNED-ARTIFACT-SMOKE` stays UNVERIFIED: no real model was downloaded.

The sections below are earlier history.

**Receipt disposition:** `PASS_WITH_LIMITS` is the status recorded in the P1B receipt and check records; it is not, by itself, validator acceptance. The earlier manifest/validator `evidence_kind: "review"` mismatch was resolved by the owner-authorised amendment recorded in `V5_AGENT_HANDOFF/AMENDMENT_manifest_review_contracts.md`. The newest available validation snapshot (20261220T1612Z) is invalid with 24 errors and computes `next_stage: P0C`, while the stored ledger pointer says `P1B`. Source/test edits since that run require fresh validation; its output is not current after those edits.

**Playbook SHA-256:** `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`  
**Historical receipt-snapshot Manifest SHA-256:** `04339cf870925ff0723783651bdf36ec0bd90e257041d85f002dd5df6b598222`  
**Base SHA:** `0a1581153bab653d8c7257df8d6b3fd2736d8c83`  
**Dependency:** P1A

## Acceptance checks

Statuses in this table are the values stored in the check records. They do not replace the stage-ledger validator result.

| Check | Status | Evidence |
|---|---|---|
| P1B-ALL-LOADER-ADMISSION | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1B-ALL-LOADER-ADMISSION.json |
| P1B-VERIFIED-TRANSPORT | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1B-VERIFIED-TRANSPORT.json |
| P1B-SAFE-MODEL-ADOPTION | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1B-SAFE-MODEL-ADOPTION.json |
| P1B-OFFLINE-FAIL-CLOSED | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1B-OFFLINE-FAIL-CLOSED.json |
| P1B-PINNED-ARTIFACT-SMOKE | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P1B-PINNED-ARTIFACT-SMOKE.json |
| P1B.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P1B.INDEPENDENT-REVIEW.json |

## Command evidence (app/env pinned NumPy 1.26.4)

| Command | Exit | Result | Log |
|---|---:|---|---|
| `python -m pytest app/tests/test_model_integrity.py app/tests/test_offline_operation.py app/tests/test_new_swap_models.py app/tests/test_model_registry_precision.py tests/test_stage2_model_lifecycle.py -q` | 0 | 121 passed, 1 skipped (WinError 1314 symlink), 1 warning, 16 subtests | `docs/audits/2027-v5/evidence/logs/P1B-safe-acquisition-tests-final-20261220T0816Z.log` (`cced9d4531f77a845d852e808bd8d4f0ec824a7cacb59eb31a5e91b2d3874887`) |
| `python -m compileall -q app/roop face_engine` | 0 | Clean | `docs/audits/2027-v5/evidence/logs/P1B-compileall-final-20261220T0816Z.log` (`b0c515e7dc73d3c83efa2bda86817d6b58508485245129a1e8ddf100445cc4c7`) |
| Focused delta-fix verification (5 files) | 0 | 31 passed, 1 skipped (no admitted hyperswap model) | `docs/audits/2027-v5/evidence/logs/P1B-review-fixes-focused-20261220T0816Z.log` (`443a2225230ddc10d6910fa2c9eed6832029b4fd94441e9a43afba4bd5ff798e`) |
| Supplemental 33-file P1B suite (pre-delta-fix snapshot, unshadowed NumPy 1.26.4) | 0 | 475 passed, 8 skipped, 0 failed, 14 subtests | `docs/audits/2027-v5/evidence/logs/P1B-supplemental-tests-clean-np126-20261220T0814Z.log` (`f7db79ab5bf002426b3a080c842404a87c9fe954b6b861a85dcf92e232830cb1`) |
| Refreshed P1A model tests (post-P1B edits) | 0 | 112 passed, 1 skipped (WinError 1314 symlink), 16 subtests | `docs/audits/2027-v5/evidence/logs/P1A-model-tests-final-20261220T0816Z.log` (`75ccc13c3423019b503f6e636b1a7ce99df8c8a190aade12267dfd26820ae587`) |

## Key fixes closed in this session

- **Independent trusted receipts for TensorRT engines:** `face_engine/core/trt_compiler.py`, `app/roop/trt_native_runner.py`, and `app/roop/trt_quant.py` no longer trust mutable adjacent `.json` sidecars as trust roots; empty-by-default receipt maps disable cached/native/quant engine deserialization until an independent build receipt pins exact SHA-256 digests. Forged engine+sidecar pairs are tested and denied before deserialization.
- **DFM upload route:** `app/routes_dfm.py` streams uploads with a hard byte cap, rejects links via `_reject_link_components` + `O_EXCL | O_NOFOLLOW`, checks `rights_qualified()`, and enforces `require_admitted_model_file()` before ORT inspection.
- **Diagnostic CLIs & TRT builder:** `app/roop/trt_session_builder.py`, `app/benchmark_speed.py`, `app/verify_trt_fps.py`, `app/tools/bench_stages.py`, `app/tools/stage3_trt_parity_gate.py`, and `app/tools/stage5b_expression_gate.py` (replaced `FaceAnalysis` glob with direct `model_zoo.get_model` on admitted `det_10g.onnx`/`w600k_r50.onnx`) fail closed before ORT.
- **Model integrity transport:** `_UnsafeModelPath(DownloadError)` fails fast without retry/wrapping on symlink/reparse/hardlink violations, rejects hardlinked `.part` before unlink/skip in `_download_resumable_locked`, re-raises in `fetch_entry`, and fixes `require_admitted_entry` calling `is_admitted_path(candidate)` without invalid `registry_data=records`.
- **CI:** `.github/workflows/ci.yml` includes `test_p1b_dfm_route_admission.py` and `test_p1b_diagnostic_cli_admission.py`.
- **NumPy 2.2.6 mystery resolved:** `G:\pinokio\api\roop-ultimate\app\env` actually has pinned **NumPy 1.26.4**; the earlier `2.2.6` error was caused by `PYTHONPATH` prepending `Python310\Lib\site-packages` ahead of `app/env`.

## Limits & structural blocker

- **UNVERIFIED P1B-PINNED-ARTIFACT-SMOKE:** Zero `STRICT_FREE` production models or acquisition URLs exist; no real model download, inference, or production readiness is claimed.
- **Windows symlink skip:** `app/tests/test_model_integrity.py:324` skipped (`WinError 1314`) due to Windows symlink privilege.
- **Validator/manifest mismatch (resolved by owner-authorised amendment):** `scripts/verification/validate_v5_stage_ledger.py:1021-1027` requires an `evidence_kind: "review"` check contract. The manifest now carries `P1B.INDEPENDENT-REVIEW` (and one for each of the other 25 stages that lacked it); the validator's pin was refreshed and its logic left unchanged. See `V5_AGENT_HANDOFF/AMENDMENT_manifest_review_contracts.md`.
- **Fresh re-run at resume (2026-12-20, same bytes):** the required pytest command again returned 121 passed, 1 skipped, 16 subtests, exit 0; `compileall` exit 0. These resume logs live outside the worktree under `V5_AGENT_HANDOFF/logs/`; the receipt keeps binding the in-worktree logs above.
- **Independent review:** `P1BIndependentSecurityReviewer_20261220T0816Z` returned `PASS_WITH_LIMITS` (`docs/audits/2027-v5/evidence/reviews/P1B-independent-review-20261220T0816Z.json`).

## Evidence reconciliation after the 0816Z snapshot

The results above preserve the original receipt-bound 0816Z command evidence and historical review. Later evidence is distinguished below; it does not convert the receipt status into validator acceptance.

### Required commands recorded at 1055Z

The P1B receipt's mandatory command entries bind the 1055Z logs. The exact required pytest command exited 0 with 121 passed, 1 skipped, 1 warning, and 16 subtests passed. `compileall` exited 0. The logs are `P1B-safe-acquisition-tests-final-20261220T1055Z.log` and `P1B-compileall-final-20261220T1055Z.log`. These are the required-command results; the broader supplemental runs below are separate evidence.

### Later supplemental results and currently unbound focused runs

- **1130Z broad supplemental suite:** `P1B-supplemental-tests-final-20261220T1130Z.log` exited 1: 963 passed, 12 failed, 13 errors, 25 skipped, 3 xfailed, and 40 subtests passed. The errors include collection failure for `test_ultramax_stage4.py` and `pipeline_3stage_sync_and_fps.py` setup failures due to missing `app/config.yaml`; the failure list also includes CodeFormer benchmark-catalogue tests. This was supplemental coverage, not the manifest's exact required command, and is not a passing suite.
- **Supplemental loader run:** `evidence/P1B-supplemental-loader-current.log` recorded 484 passed, 9 skipped, 1 failed, and 14 subtests; the failure was `test_codeformer_keeps_a_verified_w32_path_for_session_build` because its synthetic derived-file fixture was missing. `evidence/P1B-codeformer-verified-path-test-fix.log` later records that focused test passing (1 passed). These top-level logs are not listed in the receipt's evidence bindings, so the later pass does not erase the earlier failed run or independently qualify the final loader suite.
- **FaceAnalysis focused run:** `evidence/P1B-faceanalysis-allowed-path-current.log` records 2 passed. It is not part of the exact mandatory pytest command and is not listed in the P1B check records or receipt evidence bindings. Treat it as unbound focused evidence, not a stage gate or production-model smoke.

### Review and validator boundary

The latest independent review named in the check record is `P1B-independent-review-final-20261220T1057Z`. It predates the 1130Z supplemental suite and the unbound focused FaceAnalysis/CodeFormer runs; the reviewer report also says the reviewers did not execute tests. It therefore does not review those later results.

The current stage ledger pins manifest SHA-256 `ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39`, also the manifest hash in the 1057Z review. The header above preserves the older receipt-snapshot hash; it is not the current manifest hash.

The newest available validator output is `evidence/P0C-prefix-validation-requalification-20261220T1612Z.log`: `valid: false`, 24 errors, computed `next_stage: P0C`; the stored ledger pointer is `P1B`. Errors include P0C validator/test digest mismatches, P1B artifact digest mismatches, unowned P1B/P0C worktree paths, and the `next_stage` mismatch. Source/test edits since 16:12Z, including this report edit, require a fresh validation; this saved output does not describe the current tree. The receipt still pins the earlier `P1B.md` digest `7e948e3236e57a4f1694796264415e82a8671899c161c37afc747c0d23dc0dab`, so this report's new contents are not bound by the unchanged receipt.

### Items requiring requalification

- Reconcile the 1130Z supplemental failures and errors against the exact P1B scope; do not represent that supplemental run as green.
- Bind the focused FaceAnalysis result and the post-fix CodeFormer result to an explicit current evidence record if they are to support P1B; the existing logs are unbound.
- Obtain an independent review that covers the current report and the later supplemental/focused evidence.
- Refresh the P1B report digest in the authorized receipt/evidence chain and rerun the stage-ledger validator after the source/test and report edits. The 16:12Z result was invalid (24 errors, computed `next_stage: P0C` versus stored pointer `P1B`) and is stale for the current tree.
- Keep `P1B-PINNED-ARTIFACT-SMOKE` unverified: no `STRICT_FREE` production artifacts or acquisition URLs exist, so no real download/inference smoke is available.
