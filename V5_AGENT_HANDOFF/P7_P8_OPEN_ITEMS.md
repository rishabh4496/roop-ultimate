# P7 / P8 open items vs current code

Worktree checked: `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027` (read-only audit; no tests run).

Sources: `docs/audits/2027-v5/P7A–P7D`, `P8A–P8G` receipts (P8 has `.json` only, no `.md`), `evidence/checks/P7*.json`, `evidence/logs/P7D-P7D.ci-python-backend.log`, `evidence/reviews/P8-independent-review-20261221.md`.

Classes: **(a)** already fixed (evidence given) · **(b)** code fix needed · **(c)** needs owner data, hardware, models or clean host · **(d)** policy decision.

Note: `P8*.md` reports and `P7C`/`P8*` check JSONs are not present; the P8 open items come from the receipts and the P8 review. The P7D log names only 22 failing tests plus 4 errors in its section headers; the receipt says 36 failed + 4 errors, so 14 failures are not identifiable from the log.

## P7A — consent, privacy, process limits

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P7A-1 | Path digest checked, then decode reopens the path (same-user TOCTOU) | (b) | `app/project_checkpoint.py:134-141` (`file_sha256` by path); consumer in `app/roop/project_render.py` | Open the file once; hash and decode from the same handle | `app/tests/test_p7a_project_restore_decode_limits.py` |
| P7A-2 | Preview response already past final auth check may be in flight when revoke completes | (d) | `app/api.py` preview path (revocation rechecked before return) | Decide whether a lock across transmission is required; the current design is accepted by the receipt | n/a |
| P7A-3 | New portable project writes checkpoint metadata before consent | (d) | `app/project_checkpoint.py` (metadata write) | Low-severity side effect; accept or move write after consent | n/a |
| P7A-4 | OS egress denial and decoder sandboxing never demonstrated | (c) | not in code | Needs OS-level firewall / sandbox run on a clean host | n/a |
| P7A-5 | Real remote TLS proxy, Secure cookie, share-mode not validated | (c) | `app/api_access.py` share transport check | Needs a real HTTPS reverse proxy deployment | `app/tests/test_api_access.py` (extend) |
| P7A-6 | Multi-file upload: earlier accepted files stay ingested if a later one is rejected | (b) | `app/routes_facemgr.py:226-262` (`facemgr_add`: `_facemgr_ingest` runs per file in the loop) | Validate all files first, or snapshot state and restore on exception | `app/tests/test_p7a_facemgr_upload_limits.py` |
| P7A-7 | Attestation cannot prove identity, age or consent | (d) | design limit | Policy wording only | n/a |
| P7A-8 | `react-ui/dist` not built, so UI readiness test skipped | (c) | `app/tests/test_api_access.py:238` | Build the React UI (needs root `node_modules`) | same test |

## P7B — provenance / content binding

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P7B-1 | Output route verifies a path, then the streaming generator reopens it | (b) | `app/routes_output.py:494` (`verify_output_provenance(full_path)`), then `:497` `_stream_file_response(full_path)`; `_open_shared` at `:287-319` reopens by path | Open once; verify and stream from the same handle | `app/tests/test_output_range_serving.py`, `app/tests/test_output_route_layout.py` |
| P7B-2 | Stale v1 sidecar recovery branch has no direct test | (b) | `app/routes_output.py:154-183` (`_restore_transaction_receipt`); v1 status test exists only at `app/tests/test_p7_provenance_v2.py:128-134` | Add a regression test that restores over a v1 sidecar | `app/tests/test_p7_provenance_v2.py` |
| P7B-3 | No real completed-job PNG/video signed and served | (c) | `P7B.real-media-signing` UNVERIFIED | Needs a real render through postpass/API (models, GPU) | n/a |
| P7B-4 | Local self-signing is not publisher identity; no rotation, revocation or C2PA | (d) | `app/roop/provenance_v2.py` | Scope statement only; C2PA is a product decision | n/a |

## P7C — update, rollback, SBOM

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P7C-1 | No publisher trust store/key/origin; clean-host update and rollback never run | (c) | publisher verify fails closed (`app/update_manager.py`) | Owner provisions release key; run on a clean host | n/a |
| P7C-2 | Pinned manifest still says `allow_unverified: false` for clean-host rollback | (d) | field not found in `update_manifest.json` or `tools/gen_update_manifest.py`; lives in the pinned playbook manifest | Owner decides whether to re-pin (re-pinning invalidates prior receipt hashes) | n/a |
| P7C-3 | Deprecated Gradio callback update-fence has no integration test | (d) | `app/roop/core.py` legacy path | Decide whether legacy UI is supported; if yes, add the test (b) | new test near `app/tests/test_update_lock.py` |
| P7C-4 | Duplicate benchmark dispatch in `core.run` skips the runtime lease | (b) | `app/roop/core.py:2330-2334` calls `run_cli_benchmark` with no lease; guarded version is `app/run.py:316-318` (`_run_cli_benchmark`). No app caller of `core.run` found | Make `core.run` call `run._run_cli_benchmark`, or take the same lease | `app/tests/test_update_lock.py` (new case) |
| P7C-5 | SBOM covers declared Python/npm inputs only | (b) | `tools/gen_sbom.py` | Add installed-package closure from the venv | `app/tests/test_p7_gen_sbom.py` |
| P7C-6 | SBOM vulnerability scan, verified model bytes, full license audit | (c) | not in code | Needs vulnerability DB (network) and model files on disk | n/a |

## P7D — non-GPU suite and UI gates

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P7D-B1 | Test drift: test expects symbol or signature that moved | (b) | `FaceReferenceTest`: `ReferenceSample` takes 6 args (`app/roop/face_reference.py:220`); `test_route_source…`: `_route_source` is on `ProcessMgr` (`app/roop/ProcessMgr.py:3813`); `NvofPipelineTest`: `flow_tier` is on `app/roop/temporal_smart_skip.py:100`; `NvofCreateFailureIsRecorded`: `_cuda_available` missing; `EpipolarGeometricCoupling`: `compute_roll_angle` is at `face_engine/pipeline/stereo.py:257`, not on the tested class; `WiringTests`: substring not found | Update the test to the current API (or restore the attribute if the behaviour is still wanted) | the same tests |
| P7D-B2 | Behaviour assertions failing | (b) | `DeferredHash.test_finalize_inputs_does_not_hash_a_file_twice` (2 != 1: fresh digest verified again, relevant to P8F hashing); `test_partial_miss_retries_only_the_turn_that_failed` (0 != 1); `test_the_smoother_damps_jitter…`; `InpaintTest.test_strong_yaw_is_refused`; `CatalogueFollowsTheSettings` (`calls_per_frame` on None); `TestStage27PreFlightLinter` ('unknown' != 'Front'); `TestAdaptiveDetector`; `TestAdaptiveRestorationStrength`; `TestImageQualityMetrics` (LPIPS 0.289, threshold 0.30) | Fix the code where it is a real regression (start with DeferredHash); otherwise fix the fixture. Check LPIPS weights before deciding | the same tests |
| P7D-B3 | Ratchet: new broad `except` handlers in v5 files | (b) | `app/api.py` (14 handlers flagged by `TestProductionFallbackVisibility.test_no_new_silent_broad_handlers`) | Convert to `_swallowed(...)` as the rest of the code does | `test_exception_visibility` |
| P7D-C1 | 4 ERROR at setup: `scrfd_10g_bnkps` BLOCKED_UNKNOWN | (c) | strict-free admission refuses it (`app/artifact_registry.json`) | Owner rights data for the model | paste-back tests |
| P7D-C2 | `kornia` not installed (`test_feather_erodes…`, GPU imports skipped) | (c) | `face_engine/tests/*` skip messages | `pip install kornia` in the test venv (owner approved in coordinator note) | `test_feather_erodes_then_blurs_within_unit_range` |
| P7D-C3 | No detector / recognition weights on disk (`test_dry_run_60_frames`, `test_subprocess_failure_handling`, `test_csv_export_schema`, `TestStructure.test_at_least_one_model_is_installed`) | (c) | `app/models` empty of recognition model | Install the approved model files | same tests |
| P7D-C4 | V2 `typecheck`, `atier:check`, `verify:atier`, `test:e2e` need root `node_modules` (`ws@8.21.3` not in offline cache) | (c) | `react-ui-v2` scripts | Online `npm ci` at repo root | V2 scripts |
| P7D-C5 | 7 Windows symlink tests skipped (WinError 1314) | (c) | `test_update_manager.py:587`, `test_p1g_asset_privacy.py:244`, `test_model_integrity.py:326`, `test_safe_archive_extract.py:218,302`, `test_v5_stage_ledger.py:1491`, `face_engine/tests/test_runtime.py:507` | Run with Developer Mode or admin | those tests |
| P7D-C6 | Dual-build backend check skipped | (c) | `app/tests/test_backend_serves_ui_v2.py:112,120`; `react-ui/dist` absent | Build the UI (`react-ui`) | same tests |
| P7D-C7 | Physical RTX 4070 / 3060 Laptop, Linux, macOS, AMD/DirectML, multi-GPU | (c) | `docs/audits/2027-v5/P7D-support-matrix.md` | Hardware runs | n/a |
| P7D-6 | `face_engine/pipeline/provenance.py:77` hardcoded fallback key | (a) ALREADY FIXED | `provenance.py:47-90`: key from env or per-install file; line 77 is a `ValueError` for a short key; no hardcoded key found by grep | none | none |

## P8A — provider admission and portability

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P8A-1 | Physical 4070 / 3060 / CPU-only / multi-GPU L3 provider admission | (c) | receipt P8A | Hardware runs | n/a |
| P8A-2 | Driver-change cache invalidation not run | (c) | `app/roop/backend_manager.py` `_DRIVER_SMI_CACHE` | Change driver on a host, or run the test on that host | n/a |
| P8A-3 | `provenance.py` temp key / sidecar collision (concurrent cold start) | (a) ALREADY FIXED | `face_engine/pipeline/provenance.py:58-60` temp name has pid, thread id and uuid; `os.link` publish with `FileExistsError` reread at `:64-66` | none | none |
| P8A-4 | `provenance.py` trailing 1–11 bytes after PNG chunks | (a) ALREADY FIXED | `face_engine/pipeline/provenance.py:316-317` `if pos != n: return None` (fails closed) | none | none |
| P8A-5 | Embedded video provenance is signature-only when no sidecar (`expected_payload_sha256=None`) | (d) | `face_engine/pipeline/provenance.py:~397` | Decide whether to bind the payload hash at embed time | n/a |
| P8A-6 | `backend_manager.provider_admission()` has no non-test caller | (b) | defined `app/roop/backend_manager.py:354`; startup uses `canonical_provider_decision` instead (`app/roop/startup_state_machine.py:667-669`) | Call it from `execute_provider_admission`, or delete it and its tests | `app/tests/test_provider_matrix.py`, `app/tests/test_provider_fallback_is_loud.py` |

## P8B — resources

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P8B-31 | Physical 4070 / 3060 VRAM and RSS traces | (c) | receipt P8B `P8B.device-traces` UNVERIFIED | Hardware runs | n/a |
| P8B-32 | RTX 3060 <2.5 GB RSS policy | (d) | receipt P8B | Owner decision | n/a |
| P8B-33 | `vram_governor` Step 3 GPEN downgrade kept for old test contract | (d) | `app/roop/vram_governor.py:371-376` | Keep or change the test contract | `app/tests/test_vram_governor.py` |
| P8B-34 | `session_pool.pressure()` returns True when `free_mb <= 0` (clamps GPU-less admission) | (d) | `app/roop/session_pool.py:756-757` | Accept as designed, or document | n/a |

## P8C — prescan

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P8C-35 | Real-video S1 recall, VFR seek, NVDEC vs cv2 A/B | (c) | receipt P8C | Real clips and GPU | n/a |
| P8C-36 | `temporal_generation.decide_temporal_step` has no production caller | (b) | `app/roop/temporal_generation.py:32`; only callers are tests (`app/tests/test_p4_quality_event.py:4`, `app/tests/test_temporal_generation_contract.py`) | Intended call site: the per-frame presentation step in the `ProcessMgr` frame writer loop; gate writes on `decision.output_authorized`. Confirm with owner before wiring, or delete | `app/tests/test_temporal_generation_contract.py` |

## P8D — pipeline

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P8D-37 | GPU residency, DLPack, 3-stage sync (`-m gpu`) | (c) | receipt P8D | GPU run | `app/tests/test_pipeline_3stage_sync_and_fps.py` |
| P8D-38 | 600-frame A/B and multi-GPU `_copier` timing | (c) | receipt P8D | GPU run | n/a |
| P8D-39 | `graph_tune.attach_model()` lacks empty-list guard | (a) ALREADY FIXED | `app/roop/processors/graph_tune.py:933-934` (`if not providers_list or not sess_providers: return False`); `_identity` guard at `:559-563` | none (review line 930 is stale) | none |
| P8D-40 | `procmgr_batch.py` minor logging / None-guard items | (d) | review cites `:266, 628-630, 657-670`; exact defect not identified in current code | Accept as low-severity polish | n/a |

## P8E — governor

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P8E-41 | Counterbalanced 600-frame A/B, null controls, `-m perf`, UI p95 | (c) | receipt P8E | Physical GPU runs | `tests/test_performance_regression.py` |

## P8F — writer

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P8F-42 | 100k-frame / 30-job soaks, multi-GPU seams, HDR/PQ/HLG encode, power-loss durability | (c) | receipt P8F | Long runs and hardware | n/a |
| P8F-43 | `distributed_render` direct callers default `conservative_on_unknown=False` | (d) | `app/roop/distributed_render.py:90,147`; auto mode passes True at `:659,:669` | Keep for old test contract, or flip default | `app/tests/test_distributed_render.py` |
| P8F-44 | `journal.py` accepts missing `journal_schema` | (a) ALREADY FIXED | `app/roop/journal.py:376-380` rejects `None` and mismatches | none | none |
| P8F-45 | `project_checkpoint.py` silently skips non-Mapping items | (a) ALREADY FIXED | `app/project_checkpoint.py:336-341` appends a reason instead of skipping | none | none |

## P8G — release

| ID | Open item | Class | Current code evidence | Fix / what is needed | Test to cover |
|---|---|---|---|---|---|
| P8G-1 | Physical release matrix, clean-host install, publisher trust, real signing, egress denial, V2 live E2E | (c) | `docs/audits/2027-v5/RELEASE_VERIFICATION.md` (shipping BLOCKED) | Owner: hardware, clean host, release key; see P7A-4, P7C-1, P7B-3 | n/a |

## Totals (rows)

| Class | Count | Rows |
|---|---|---|
| (a) already fixed | 6 | P7D-6, P8A-3, P8A-4, P8D-39, P8F-44, P8F-45 |
| (b) code fix needed | 11 | P7A-1, P7A-6, P7B-1, P7B-2, P7C-4, P7C-5, P7D-B1, P7D-B2, P7D-B3, P8A-6, P8C-36 |
| (c) owner data / hardware / models / clean host | 22 | P7A-4, P7A-5, P7A-8, P7B-3, P7C-1, P7C-6, P7D-C1…C7, P8A-1, P8A-2, P8B-31, P8C-35, P8D-37, P8D-38, P8E-41, P8F-42, P8G-1 |
| (d) policy decision | 12 | P7A-2, P7A-3, P7A-7, P7B-4, P7C-2, P7C-3, P8A-5, P8B-32, P8B-33, P8B-34, P8F-43, P8D-40 |

Total 51 rows. The 36 failing tests in P7D are covered by P7D-B1, P7D-B2, P7D-B3, P7D-C1…C3 and P7D-C5, but only 22 of them are named in the log.

## Top code fixes

1. **P7B-1** `app/routes_output.py:494-497`: verify and stream the same file handle (closes the verify-to-reopen race).
2. **P7A-6** `app/routes_facemgr.py:226-262`: a rejected later upload must not leave earlier faces ingested.
3. **P8C-36 / P8A-6**: `decide_temporal_step` and `provider_admission` have no production caller. Wire them to the call sites above, or delete them.
