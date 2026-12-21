# V5 Readiness Receipt — P7D Pre-Optimization Release-Candidate Preflight

**Recorded:** 2026-12-21  
**Branch / HEAD:** `feat/roop-ultimate-2027` / `0a1581153bab653d8c7257df8d6b3fd2736d8c83` (dirty worktree preserved; 859 entries with `-uall` at checkpoint start, plus current P7D edits/logs)  
**Authoritative playbook:** `roop_ultimate_2027_master_upgrade_playbook_v5.md` (lenient edition, SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`)  
**Release status:** **PRE-OPTIMIZATION PREFLIGHT ONLY — NOT FINAL RELEASE CERTIFICATION.** Final release qualification occurs inside P8G. Hardware/GPU, live-media, clean-host install/update, and production publisher trust remain `UNVERIFIED`.

---

## 1. Whole-prefix stage ledger (P0A–P7C, 34 / 42 accepted)

Validated with `portable/runtime/venv/Scripts/python.exe scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .`:
- Prior to binding P7D: `valid: true`, `errors: []`, `warnings: 146`, `next_stage: "P7D"`, ledger SHA-256 `dc799186faaebfe6af1842a756f9eca460b234ce79b1048a95c268c8b688df8d`.
- Accepted pillars: **P0** (P0A–P0D), **P1** (P1A–P1G), **P2** (P2A–P2D), **P3** (P3A–P3C), **P4** (P4A–P4C), **P5** (P5A–P5F), **P6** (P6A–P6D), **P7** (P7A–P7C).
- All 34 accepted receipts use lenient mode with `PASS_WITH_LIMITS` (or `PASS_CORE_WITH_OPTIONAL_BLOCKERS` for P3C).
- P7C receipt SHA-256: `0c87eb89a9cc470a4d2f20a35e06845bd2fe4345f4c97d3cbb1512003526fb1a`.
- Carried-forward limits from P7A–P7C:
  - **P7A:** Local operator attestation cannot prove real-world identity/age/consent; OS-wide egress denial and decoder sandboxing unverified; real HTTPS reverse-proxy/TLS deployment unverified; local check-to-open TOCTOU and in-flight preview revocation race remain residual.
  - **P7B:** Install-local Ed25519 key proves local integrity only (not publisher identity, consent, or C2PA); no real completed-job PNG/video render was signed and served end to end; verify-to-stream replacement race and stale-v1 recovery branch carried to P8G.
  - **P7C:** No production publisher trust store/key/origin is provisioned (fails closed); clean-host live update and rollback were not executed; SBOM covers declared Python/npm inputs and registry-declared model rights only (not installed wheel/native closure or verified model bytes); deprecated Gradio callback update fence and direct `core.run` benchmark dispatch remain residual.

---

## 2. Current P7D gate verification results (post-fix)

All commands executed serially from `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027` using `portable/runtime/venv/Scripts/python.exe` (Python 3.10.18) with clean per-process Git environment (no malformed `GIT_CONFIG_*` inherited).

| Gate / Command | Exit | Counts / Result | Evidence log & SHA-256 |
|---|---:|---|---|
| `python -m compileall -q app face_engine` | `0` | Clean compile | `docs/audits/2027-v5/evidence/P7D-compileall-20261221-p7d-fix.log` (`c1e97067c5f479a44a6f57297a0a8f87a59d181c3c529910f8bf059094bc3abb`) |
| Exact P7D combined integration (`app/tests/test_backend_serves_ui_v2.py app/tests/test_ui2_integration.py app/tests/test_ui2_readiness_glue.py tests/test_ui_v2_api_contract.py app/tests/test_update_manager.py app/tests/test_update_health.py -q -p no:cacheprovider -rs`) | `0` | **97 passed, 3 skipped, 0 failed** (15.70s) | `docs/audits/2027-v5/evidence/P7D-integration-20261221-p7d-fix.log` (`7497d264161719861d84b208b1a6d0578fb199be597cb4884b77d73f17b8e70c`) |
| `python tools/gen_update_manifest.py --check` and `--check-working-tree` | `0 / 0` | HEAD & worktree match contract | `docs/audits/2027-v5/evidence/P7D-update-manifest-check-20261221-p7d-fix.log` (`ec3a7e3f22ebc41799547d5c0859afca327d0185e9ed9c8d4c52057e1ed52ddb`) |
| React V2 local gates (`lint`, `types:check`, `build`, `verify:offline`, `test:render-checks`) | `0` each | All 5 passed | `docs/audits/2027-v5/evidence/P7D-react-gates-20261221-p7d-fix.log` (`da9961abb1499a804e7f64ba67cc3197d0edb3156d39e84cc9e5d3f32a3d99d2`) |
| React V2 root-dep gates (`typecheck`, `atier:check`, `verify:atier`, `test:e2e`) | `1` each | **UNVERIFIED** — missing root `node_modules/typescript` and `node_modules/tsx` (root offline `npm ci` misses `ws@8.21.3`; no network install done) | Same React log above |
| Full non-GPU Python suite (`python -m pytest -m "not gpu" -q -p no:cacheprovider -rfE -rs`) | `1` | **9,734 passed, 36 failed, 4 errors, 127 skipped, 464 deselected, 2 xfailed** (10m35s; down from 178 failed / 9,579 passed pre-fix) | `docs/audits/2027-v5/evidence/P7D-python-nongpu-20261221-p7d-fix.log` (`544e04561600e087922afe4a49acd2dc404d18e0eddb91d043cf3b2f9fd43dd4`) |

### Exact skip reasons on P7D integration suite
- `app/tests/test_backend_serves_ui_v2.py:112` & `:120`: `both builds are needed to tell them apart` (`react-ui/dist` absent).
- `app/tests/test_update_manager.py:587`: `directory symlinks are unavailable in this environment: [WinError 1314] A required privilege is not held by the client`.

### Full non-GPU suite residual 40 items (36 failed + 4 setup errors)
No P7A/P7B/P7C/P7D production safeguard was weakened. Root causes of the remaining 40 items:
- **4 setup errors — P1A strict-free rights admission (kept intact):** `face_engine/tests/test_pipeline.py` fixture requests `scrfd_10g_bnkps` (`BLOCKED_UNKNOWN`).
- **1 missing optional dependency:** `face_engine/tests/test_boosted.py::test_feather_erodes_then_blurs_within_unit_range` (`kornia` absent in portable venv; pre-existing at HEAD `0a15811`).
- **7 missing worktree ONNX weights (`app/models`) + 2 related detector-weight failures:** `app/tests/test_bench.py` (5), `tests/test_recognition_pipeline.py` (1), `tests/test_stage0_benchmark.py` (1), plus `tests/test_benchmark_runner.py` (2: `Face detector found no faces in benchmark reference image`).
- **24 other pre-existing / WIP / v5-ratchet items** (note: parent handoff reference `V5_AGENT_HANDOFF/logs/final/fails-at-base-too.txt` is outside the worktree; **do not** label all 24 purely pre-existing at HEAD `0a15811`): specifically, `test_exception_visibility.py` flags new silent/unannotated broad handlers in v5 files (`api.py`, `roop/ProcessMgr.py`, `roop/project_render.py`, `roop/track_permission.py:122`, `routes_autotune.py:336`, `routes_projects.py:382,443,453`, `routes_queue.py:1097`, `update_manager.py:650`), and `test_phase_harness_contracts.py` flags 67 modules lacking `unittest_shim.load_tests` (including new v5/P7 modules). Other items: `test_audit_regressions`, `test_batcher_mask_exclusion`, `test_face_reference`, `test_fatal_cuda_abort`, `test_hardware_fallback_surfacing`, `test_identity_algebra`, `test_kissing_and_bystander_fixes`, `test_landmark_symmetry`, `test_occlusion_wiring`, `test_rotated_pass`, `test_source_portfolio` (WIP), `test_stage5b_expression_restorer`, `test_stage5b_restorer_chain`, `test_temporal_identity` (WIP), `test_interacting_faces_and_occlusions`, `test_nvof_pipeline` (2), `test_stage27_preflight_linter_flamegraph_workstation`, `test_stage3_adaptive_detector`, `test_stage6_restore_ultra`, `test_stereo_epipolar_disparity` (WIP), `test_ultramax_e2e`.
- **2 pre-P7A test-fixture vs P7A-safeguard items:** `app/tests/test_stage_telemetry_and_busy.py::DeferredHash::test_finalize_inputs_does_not_hash_a_file_twice` (P7A intentionally re-verifies digests in `finalize_inputs`), `app/tests/test_target_path_resolution.py::TargetPathResolution::test_add_path_accepts_a_pinokio_temp_drop` (fake PNG probe bytes rejected by P7A decode limits).

### Summary of test-fixture fixes applied in this P7D resume (zero production changes)
1. Fixed 2 in-process `update_lock._THREAD_LOCK` lease leaks in `app/tests/test_p7a_consent_revocation.py` and `app/tests/test_p7a_project_consent.py` (plus lease cleanup in mocked `_start_existing_project` callbacks in `test_stage14_async_state.py`, `test_selected_face_safety.py`, `test_target_media_isolation.py`).
2. Updated pre-P7A fixtures (`consent_attested: True`, `intended_use.acknowledged` / `_terms_refusal`, `_authorize_project_consent`, `_check_preview_consent`, `_remember_preview_output`) in `test_batch_matrix_queue.py`, `test_stage14_async_state.py`, `test_identity_lab.py`, `test_identity_stage20_routes.py`, `test_selected_face_safety.py`, `test_runtime_hardening.py`, `test_target_media_isolation.py`, `test_detector_failure_visibility.py`, and `test_phase12_settings_streamlining.py`.
3. Signed synthetic probe files with a temporary test-only P7B local key via `provenance_v2.publish_local_receipt` in `test_output_range_serving.py` (with valid MP4 `ftypisom` header) and `test_safe_paths.py`.
4. Fixed stale fixtures/assertions in `test_stage15_identity_audit.py` (real 4x4 PNG), `test_stage3_dfm_adapter.py` (`[0, 1]` blob), `test_p1g_asset_privacy.py` (`embedding_space_id` + tuple unpack), `test_launcher_activation.py` (`update_manager.py apply`, `../react-ui/scripts/verify-build.mjs`, `[update] FAIL`), `test_react_launcher_serves_build.py` (`update.js` `path: "app"` + `cd ../react-ui-v2`), and `test_settings_wiring.py` (`preview_consent_id`, `consent_attested`, `_consent_operation`).

---

## 3. Blocked models, strict-free availability, and support matrix

See `docs/audits/2027-v5/P7D-support-matrix.md`. Rights enforcement lives in `app/artifact_registry.json` and runtime admission:
- `scrfd_10g_bnkps` remains `BLOCKED_UNKNOWN` (P1A); strict-free runtime admission refuses it.
- No unauthorized model was downloaded or admitted.
- Declared-input SBOM & model-rights BOM: `docs/audits/2027-v5/evidence/P7C-software-sbom.cdx.json` and `P7C-model-rights-bom.cdx.json`.

---

## 4. Security, privacy, and rollback summary

- Intended-use terms, project-scoped consent attestation, revocation, decode limits, path confinement, P7B Ed25519/JCS final-byte detached receipts, P7C signed candidate verification (fail-closed without provisioned publisher trust), `update_lock` admission leases, and Pinokio `update.js` gated `apply` + `post-fail` rollback ordering remain intact.
- Known unfixed pre-P8 finding carried forward: `face_engine/pipeline/provenance.py:77` fallback string `offline_standard_profile:cuda:12gb` when profiling fails.

---

## 5. UNVERIFIED (must not be claimed as qualified)

- Physical GPU qualification on **RTX 4070 Desktop 12 GB** and **RTX 3060 Laptop 6 GB** (separate targets; never averaged or copied).
- 600-frame counterbalanced A/B benchmarks with null controls, soak tests, and real-media held-out evaluations.
- **Linux**, **macOS**, **Windows AMD/DirectML**, and multi-GPU runtime qualification.
- Live Playwright E2E (`npm run test:e2e:live`) and root-dependency-gated mock E2E / `typecheck` / `atier:check` / `verify:atier`.
- Clean-host fresh install, offline install, live update/rollback, and production publisher trust root/key provisioning.
- OS-level egress denial and decoder process sandboxing.
- Independent read-only P7D review: **`PASS_WITH_LIMITS`** — `docs/audits/2027-v5/evidence/reviews/P7D-independent-review-20261221.md` (and `.json`). No safeguard weakening found across all 19 edited test files or targeted production checks.
- Real completed-job PNG/video provenance signing end to end.
