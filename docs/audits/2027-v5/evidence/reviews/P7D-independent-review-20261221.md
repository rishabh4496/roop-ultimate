# P7D Independent Read-Only Review — 2026-12-21

**Reviewer:** independent read-only subagent (`1ac06791-a2a3-48d1-b0da-97fce756d896`)  
**Worktree:** `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`  
**Verdict:** **`PASS_WITH_LIMITS`** (under the authoritative root lenient playbook, SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`)

## 1. Scope reviewed
- All 19 test files updated/added in this P7D resume (16 modified tracked + 3 untracked: `test_p7a_consent_revocation.py`, `test_p7a_project_consent.py`, `test_p1g_asset_privacy.py`).
- Targeted safeguard definitions in `app/api.py`, `app/api_access.py`, `app/safe_paths.py`, `app/routes_output.py`, `app/roop/provenance_v2.py`, `app/roop/artifact_registry.py`, `app/roop/processors/frame/dfm_swapper.py`, `app/update_manager.py`, `update.js`, and `app/roop/core.py`.
- All 5 P7D evidence logs:
  - `docs/audits/2027-v5/evidence/P7D-compileall-20261221-p7d-fix.log` (`EXIT_CODE=0`)
  - `docs/audits/2027-v5/evidence/P7D-integration-20261221-p7d-fix.log` (`EXIT_CODE=0`; 97 passed, 3 skipped, 0 failed)
  - `docs/audits/2027-v5/evidence/P7D-update-manifest-check-20261221-p7d-fix.log` (`HEAD_EXIT=0 WORKTREE_EXIT=0`)
  - `docs/audits/2027-v5/evidence/P7D-react-gates-20261221-p7d-fix.log` (`lint`, `types:check`, `build`, `verify:offline`, `test:render-checks` exit 0; `typecheck`, `atier:check`, `verify:atier`, `test:e2e` exit 1 on missing root `node_modules`)
  - `docs/audits/2027-v5/evidence/P7D-python-nongpu-20261221-p7d-fix.log` (SHA-256 `544e04561600e087922afe4a49acd2dc404d18e0eddb91d043cf3b2f9fd43dd4`; `36 failed, 9734 passed, 127 skipped, 464 deselected, 2 xfailed, 10 warnings, 4 errors in 635.93s`, `EXIT_CODE=1`)
- `.github/workflows/ci.yml` and `docs/development/CONTRIBUTING.md`.

## 2. Verdict rationale
- **No production safeguard was weakened** across any of the 19 test files or targeted production checks (consent, intended-use terms, revocation, decode limits, path confinement, P7B Ed25519/JCS detached receipts, P1A rights admission, `update_lock` leases, `update.js` gated `apply` + `post-fail`, cancellation propagation).
- Two real in-process `update_lock._THREAD_LOCK` test leaks were fixed cleanly in `test_p7a_consent_revocation.py` and `test_p7a_project_consent.py` (plus lease release in mocked `_start_existing_project` callbacks).
- All 40 remaining non-GPU Python items were independently parsed and verified:
  - 4 setup errors: P1A `BLOCKED_UNKNOWN` (`scrfd_10g_bnkps`) — strict-free rights gate intact.
  - 1 missing optional dep: `kornia` (`face_engine/tests/test_boosted.py`).
  - 7 missing ONNX weights (`test_bench.py` x5, `test_recognition_pipeline.py`, `test_stage0_benchmark.py`) + 2 related detector-weight failures (`test_benchmark_runner.py` x2: no faces found in reference image).
  - 2 P7A safeguard vs pre-P7A fixture mismatches (`test_stage_telemetry_and_busy.py` `2 != 1` digest re-hash; `test_target_path_resolution.py` fake PNG probe rejected by decode limits).
  - 24 other items including **new v5 code findings** that must NOT be mislabeled purely pre-existing: `test_exception_visibility.py` (new silent broad handlers in `api.py`, `ProcessMgr.py`, `project_render.py`, `track_permission.py`, `routes_autotune.py`, `routes_projects.py`, `routes_queue.py`, `update_manager.py`) and `test_phase_harness_contracts.py` (67 modules missing `unittest_shim.load_tests`).

## 3. Residual findings & carried-forward limits
- **HIGH (environment, carried UNVERIFIED):** worktree-root `node_modules` absent (`ENOTCACHED` on `ws-8.21.3.tgz`), blocking React V2 `typecheck`, `atier:check`, `verify:atier`, and mock `test:e2e`.
- **MEDIUM (accuracy):** `V5_AGENT_HANDOFF/logs/final/fails-at-base-too.txt` lives outside the worktree; keep citations explicit about its parent location.
- **LOW (coverage):** `test_stage3_dfm_adapter.py` has no admitted-DFM runtime test while `user-dfm` is rights-blocked; `.github/workflows/ci.yml` `python-p1b-admission` does not explicitly list `test_p7a_consent_revocation.py`, `test_p7a_project_consent.py`, or `test_p1g_asset_privacy.py`.
- **UNVERIFIED:** `npm run test:e2e:live`, Windows symlink skips (`[WinError 1314]`), dual-build `test_backend_serves_ui_v2.py:112,120`, 464 deselected GPU tests, RTX 4070 / RTX 3060 / Linux / macOS / AMD / multi-GPU, live-media, clean-host install/update, and production publisher trust.
