## 2026-12-21 how to test (exact commands)

Run everything from the worktree `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`, using the venv `portable/runtime/venv/Scripts/python.exe` and `PYTHONPATH=C:/Users/rishr/AppData/Local/Temp/roop-v5-test-deps-p7b-rerun-20261221` (contains pytest, av, kornia).

**Full non-GPU suite** (foreground, one suite at a time):
```bash
cd /g/pinokio/api/roop-ultimate/.worktrees/feat-roop-ultimate-2027
PYTHONPATH=C:/Users/rishr/AppData/Local/Temp/roop-v5-test-deps-p7b-rerun-20261221 \
  portable/runtime/venv/Scripts/python.exe -m pytest -m "not gpu" -q -p no:cacheprovider -rfE \
  --continue-on-collection-errors --basetemp=C:/Users/rishr/AppData/Local/Temp/roop-pytest-<unique-tag>
```
- Use `-rfE` only. Adding `-rs` hides the failure ids.
- **GPU suite:** same command with `-m gpu -rfEs` instead of `-m "not gpu" -rfE`.
- **Unique `--basetemp` rule:** every run gets its own new directory (`<unique-tag>` = run name and timestamp). Reusing a temp dir caused `WinError 145` (directory not empty) in an earlier run.
- Run big suites in the foreground, one at a time. Backgrounded pytest is EcoQoS-throttled (timings about 2x slow). Host-timing tests flake when two suites run at once.

**Other gates (same worktree):**
- Ledger validator: `py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .`
- Manifest checks: `python tools/gen_update_manifest.py --check` and `python tools/gen_update_manifest.py --check-working-tree`
- React V2 (run from the worktree root): `npm --prefix react-ui-v2 run lint`, `npm --prefix react-ui-v2 run types:check`, `npm --prefix react-ui-v2 run test:e2e` (mock e2e was 91 passed). `typecheck`, `atier:check`, `verify:atier` need root `node_modules` (see BLOCKERS.md B).

### Suite runs (non-GPU), counts from the last summary line of each log in `V5_AGENT_HANDOFF/logs/final2/`

| Run | Log | Result | Time |
|---|---|---|---|
| r1 | no log in `logs/final2/` | not recorded here | - |
| r2 | `full-suite-not-gpu-r2.log` | 34 failed, 9744 passed, 119 skipped, 464 deselected, 2 xfailed, 4 errors | 657 s |
| r3 | `full-suite-not-gpu-r3.log` | 33 failed, 9745 passed, 119 skipped, 464 deselected, 2 xfailed, 4 errors | 655 s |
| r4 | `full-suite-not-gpu-r4.log` | 11 failed, 9762 passed, 128 skipped, 464 deselected, 2 xfailed, 0 errors | 648 s |
| r5 | `full-suite-not-gpu-r5.log` | **0 failed**, 9777 passed, 128 skipped, 464 deselected, 2 xfailed, 0 errors. Last fully green non-GPU run. | 648 s |
| r6 | `full-suite-not-gpu-r6.log` | 9 failed, 9892 passed, 74 skipped, 530 deselected, 2 xfailed, 11 errors (exit 1). Since fixed by test edits. | 837 s |
| r7 | `full-suite-not-gpu-r7.log` | **crashed**, exit 139 (Windows access violation) at about 12%, inside `app/tests/test_detect_cost.py` (`test_hybrid_wrapper_honours_aux`). No summary line. | - |
| r8 | `full-suite-not-gpu-r8.log` | **crashed**, exit 139 at ~72% inside `app/tests/test_swap_identity_isolation.py::recognition_references` (pure ast.walk). See `PAUSED_CHECKPOINT_20261221_CLOSURE.md` for hypotheses. | - |

### GPU runs (`-m gpu -rfEs`), counts from the last summary line

| Run | Log | Result | Notes |
|---|---|---|---|
| r1 | `gpu-suite-r1.log` | 33 failed, 301 passed, 62 skipped, 7 xfailed, 62 errors (exit 1) | no extras |
| r2 | `gpu-suite-r2.log` | 10 failed, 349 passed, 64 skipped, 9 xfailed, 94 errors (exit 1) | + av, kornia, models, fixture |
| r3 | `gpu-suite-r3-override.log` | 7 failed, 352 passed, 64 skipped, 9 xfailed, 94 errors (exit 1) | + `ROOP_OWNER_LOCAL_RIGHTS` override |

### Known test conditions

| Condition | Effect | What to do |
|---|---|---|
| GPU tests whose weights the strict-free rights gate refuses | Reported as **SKIPPED** with the reason (`conftest.py`) | Set `ROOP_KEEP_RIGHTS_FAILURES=1` to see the real failures |
| `ROOP_OWNER_LOCAL_RIGHTS=<abs path to app/models/owner_local_rights.json>` | Opt-in, local-only override for 20 local weights (exact sha256 and size; logged on first use). `tools/gen_sbom.py` refuses while it is set. The registry is unchanged (0 STRICT_FREE). | Set only for local GPU runs. Never commit the file. |
| 3 cooperative-cancel GPU tests | Fail on timing: Stage 3 never retired a frame, or the render finished first | Recorded limit, not fixed. Hardware/timing bound. |
| `tests/test_pipeline_3stage_sync_and_fps.py` (GPU) | Errors with `0 faces detected`, because the detector is rights-blocked | Set the override above |
| `face_engine/tests/test_server.py` | Failures depend on an earlier render test | Run it after the render test, or in the same order as the full suite |
| Earlier known-red items | See `PILLAR_CLOSURE_P2_P7.md` (its "Still open" lists). The closure doc does not number them as 8. | Treat as open; do not relabel as pass |
| Symlink tests (WinError 1314) | Skipped without Developer Mode or admin | Run with Developer Mode or admin for full coverage |

### New test files added this session (named in the closure docs)

- `app/tests/test_p1c_offline_bootstrap.py`, `test_launcher_activation.py`, `test_launcher_conditions.py`, `test_launcher_e2e_harness.py`, `test_launcher_provider_override.py`
- `app/tests/test_p1d_closure.py`, `test_p1e_migrate_facesets.py`, `test_p1g_source_routes_http.py`, `test_owner_local_rights.py`
- `app/tests/test_p2a_detection_holdout.py`, `test_p2a_observation_dto.py`, `test_p2a_rescue_budget.py`, `test_p2a_rotation_contract.py`, `test_p2a_rotation_oracle.py`
- `app/tests/test_p2b_visibility_alignment.py`, `test_p2b_profile_fallback.py`, `test_p2d_hard_protection.py`
- `app/tests/test_eye_mouth_passthrough.py`, `test_new_swap_models.py`, `test_one_euro_residuals.py`
- `app/tests/test_p6_render_plan.py`, `test_p6_queue_transitions.py`, `test_p6_review_events.py`, `test_p6_pts_rescale.py`
- `app/tests/test_output_verified_handle.py`, `test_p7a_facemgr_upload_limits.py`, `test_phase_harness_contracts.py` (load_tests hook)
- `react-ui-v2/.render-check/render-recovery-desk.mjs` (P6D)

## Earlier sessions (kept)

# Current checkpoint notice — 2026-12-21 10:35 UTC (PAUSED, 42/42 BOUND)

Read [PAUSED_CHECKPOINT_20261221_P8G_COMPLETE.md](PAUSED_CHECKPOINT_20261221_P8G_COMPLETE.md) and [LIVE_STATUS.md](LIVE_STATUS.md) first. They supersede every older test summary in this file.

- **Ledger validation:** `VALIDATOR_EXIT=0`, `valid=true`, `errors=0`, `warnings=166`, **42/42 accepted**, `next_stage=null` ([LEDGER_VALIDATION_CURRENT.json](LEDGER_VALIDATION_CURRENT.json)).
- **Latest post-bind hardening & visibility checks (2026-12-21):**
  - `P8G-visibility-and-graph-tune-final-20261221.log`: **59 passed, 0 failed, 2 deselected**, EXIT `0`, SHA `9f70399b4ec1ecd1f7258b4413d45acfa0aa243132217e441f8255293532028f`.
  - `P8G-post-review-hardening-20261221.log`: 312 passed, 2 skipped, 1 failure (`graph_tune.py:712` — fixed immediately and re-verified green above), SHA `3d417979f3cb3fab582a21a4c2bde6b384644435c10114ad3226ba2b8f86a9fe`.
  - `update_manifest.json` regeneration + checks: `MANIFEST_HEAD=0`, `MANIFEST_WT=0`, `test_update_manifest_head.py` **9 passed, 0 failed**, EXIT `0`; `git diff --check` EXIT `0`; `ci.yml` YAML valid (`CI_YAML_OK`).
- **P8A–P8F serial manifest suites (all EXIT `0`):** **1,191 passed, 11 skipped, 0 failed** (+29 provenance passed):
  - P8A: `112 passed, 3 skipped` (`cb6c80c3…`) + provenance `29 passed` (`fc0a1a9a…`)
  - P8B: `202 passed` (`206f33fc…`)
  - P8C: `199 passed` (`0aa647eb…`)
  - P8D: `170 passed, 7 skipped` (`f4315c09…`)
  - P8E: `251 passed, 1 skipped` (`6456547d…`)
  - P8F: `257 passed` (`0d473238…`)
- **P7D gate logs (pre-visibility/probe fixes):**
  - `compileall`: EXIT `0` (`c1e97067…`)
  - Integration: **97 passed, 3 skipped, 0 failed**, EXIT `0` (`7497d264…`)
  - Full non-GPU Python suite: **9,734 passed, 36 failed, 4 errors, 127 skipped, 464 deselected, 2 xfailed**, EXIT `1` (`544e0456…`, down from 178 failed). Not yet rerun after the visibility/probe fixes.
  - React V2: `lint`, `types:check`, `build`, `verify:offline`, `test:render-checks` EXIT `0`; `typecheck`, `atier:check`, `verify:atier`, `test:e2e` EXIT `1` (missing root `typescript` & `tsx`; 44 tarballs absent offline).
- **Test runner note:** use `portable/runtime/venv/Scripts/python.exe` with `PYTHONPATH=C:\Users\rishr\AppData\Local\Temp\roop-v5-test-deps-p7b-rerun-20261221` and clean per-process `GIT_CONFIG_*` when running Git-related tests.

---

## Historical notice (superseded by PAUSED_CHECKPOINT_20261221_P8G_COMPLETE.md) — 2026-12-21 09:38 UTC

Read [PAUSED_CHECKPOINT_20261221_P7D.md](PAUSED_CHECKPOINT_20261221_P7D.md) first. It supersedes every older status in this file. Current ledger: valid=true, 0 errors, 146 warnings, 34/42 accepted, next P7D; P7C is bound PASS_WITH_LIMITS. P7D broad non-GPU suite: 178 failed, 9,579 passed, 140 skipped, 464 deselected, 2 xfailed, 4 errors, exit 1. The exact failure index is P7D_FAILURE_TRIAGE.md. Preserve the worktree and do not start P8 before P7D acceptance.

---

# Live test update — 2026-12-21T07:17:00Z (historical; superseded by LIVE_STATUS.md)

> Current test evidence and exact log hashes: [`LIVE_STATUS.md`](LIVE_STATUS.md), updated 2026-12-21 08:27 UTC. The P7C 115/1 result is interim and is not a gate result.

## Live override — 2026-12-21T07:17:00Z

This is the current testing state; older sections below are historical and superseded where they conflict.

- **P7C required suite:** `python -m pytest app/tests/test_update_manager.py app/tests/test_update_health.py app/tests/test_update_manifest_head.py app/tests/test_update_check_route.py -q` — **53 passed, 6 failed, 1 skipped**. It ran with app Python 3.10.20 and pytest 8.3.4 supplied by the existing temporary `PYTHONPATH` at `C:\Users\rishr\AppData\Local\Temp\roop-v5-test-deps-p7b-rerun-20261221`; inherited malformed `GIT_CONFIG_*` entries were removed from that test process. All six failures are in `SyncBranchTests` setup when Git treats a local Windows temp origin as an SSH remote; no updater assertion was reached. The test fixture fix is in progress. Keep the failed log; do not convert it to a pass.
- **P7C generator checks:** `python tools/gen_update_manifest.py --check-working-tree` and `--check` passed after regeneration, but this evidence predates the current safety fixes and must be rerun after the source stops changing.
- **P7C SBOM:** `python -m pytest app/tests/test_p7_gen_sbom.py -q` — **9 passed, 0 failed**, exit 0. Log: `docs/audits/2027-v5/evidence/P7C-sbom-tests.log`. Generated worktree artifacts: software SBOM 166 components, SHA-256 `21fc5659fb75429e9421ee32501882fedc68cd4a41a04b64add5b5ee540c4749`; model-rights BOM 126 components, SHA-256 `4234ba8d5a493d3f40b2ce2dfe8f9d8ff1ecc9f657b8559ba5316b40c597e454`. Coverage is declared Python/npm and registry-declared model rights, not installed/native dependency closure or model-byte verification.
- **P7D:** CI/docs review was static only. Mandatory non-GPU Python, integration and React gate commands have not been rerun for this checkpoint; live E2E and hardware evidence are unverified.
- The historical full non-GPU result of 9,559 passed, 52 failed, 4 errors is stale and is not a current test result.

## P7B — rerun against the current feature worktree

- Mandatory command: `python -m pytest tests/test_stage22_nle_vfx_provenance.py app/tests/test_output_route_layout.py -q` — **21 passed, 0 failed, 0 skipped**, exit 0. Log: `logs/stage-audit-r2/P7B.provenance-tests-final-20261221.log`.
- Supplemental command: `python -m pytest app/tests/test_p7_provenance_v2.py app/tests/test_api_access.py -q` — **55 passed, 0 failed, 1 skipped**, exit 0. The skip is the existing React distribution readiness case. Log: `logs/stage-audit-r2/P7B.contract-and-access-tests-final-20261221.log`.
- Both runs used the feature worktree as cwd, the existing app Python 3.10 environment, a temporary target for pinned pytest/cryptography/rfc8785 packages, and a test-only `ROOP_PROVENANCE_KEY`. No app venv or dependency manifest was modified for test setup.
- P7B was bound after these runs. JSON/AST checks and scoped `git diff --check` passed; validator is valid with zero errors and next P7C.

## P7C — not yet verified

- No P7C manifest suite, generated-manifest check, rollback/recovery tests, or final independent delta review has completed in this checkpoint.
- Required playbook command: `python -m pytest app/tests/test_update_manager.py app/tests/test_update_health.py app/tests/test_update_manifest_head.py app/tests/test_update_check_route.py -q`.
- Also run the documented generator check command after verifying it from `python tools/gen_update_manifest.py --help`. Keep clean-host/live update execution `UNVERIFIED` if unavailable.

---

# Historical test update — 2026-12-21T05:10:20Z (superseded)

- `python -m pytest app/tests/test_api_routes.py app/tests/test_ui_api_surface.py app/tests/test_offline_operation.py app/tests/test_ui_job_recovery.py -q`: **35 passed, 0 failed, 0 skipped** (P7A; final4 evidence log).
- Expanded P7A backend threat suite (14 files listed in `P7A.lenient.json`): **147 passed, 0 failed, 1 skipped, 43 subtests**; skip is UI distribution readiness because `react-ui/dist` is absent. Pytest log marker `PYTEST_EXIT=0`; outer PowerShell runner lingered and was interrupted after pytest returned.
- Independent P7A review: `PASS_WITH_LIMITS`, no High/Medium default bypass. Read-only review did not rerun tests.
- P7B tests and crypto dependencies have not yet run in this environment; both `cryptography` and `rfc8785` are currently absent.

---

# Live test update — 2026-12-21T03:00:14Z

These results are **pre-final P7A evidence** because the consent revoke/start race fix is in progress. Rerun the affected suites after its last code edit.

| Check | Actual result | Log |
|---|---|---|
| P7A manifest route/offline suite | 35 passed, 0 failed, 0 skipped, exit 0; one OpenTelemetry deprecation warning | `logs/stage-audit-r2/P7A.security-regressions-final.log` |
| Expanded P7A backend threat suite | 244 passed, 3 skipped, 101 subtests passed, exit 0; 4 deprecation warnings | `logs/stage-audit-r2/P7A.backend-threat-cases-final-rerun.log` |
| Preview render-lockout focused test | 6 passed after replacing a string patch that imported real `roop.core`/ONNX GPU preflight | `logs/stage-audit-r2/P7A.preview-render-lockout-final.log` |
| React V2 render-check chain | exit 0; preview and live consent checks passed | `logs/stage-audit-r2/P7A.react-render-checks-final.log` |
| React V2 direct render authorization check | 4 passed, exit 0 | `logs/stage-audit-r2/P7A.react-render-authorization-final.log` |
| React V2 lint/build | both exit 0; build warns the main chunk is 508.92 kB (>500 kB advisory) | `P7A.react-lint-final.log`, `P7A.react-build-final.log` |

The first broad backend run ended with Windows fatal exception `0xc0000008` inside ONNX Runtime preflight from `app/tests/test_preview_render_lockout.py`; retained at `P7A.backend-threat-cases-final.log` as a failed run, not counted as passing evidence. The test was isolated and passed alone, and the expanded suite then passed. The full non-GPU repository suite remains previously recorded RED and must be reconciled before final P7D/P8G release claims.

---

# Test evidence — 2026-12-20T23:32:07Z (newest first; older sections below are history)

Run from the worktree root. pytest ONLY through the app venv and the wrapper, with explicit file paths:
```powershell
G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\run_pytest.py <explicit test files> -q -p no:cacheprovider
```
Validator: `py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .` → exit 0, valid, errors 0, warnings 94, next P7A.

| Scope | Log | Result |
|---|---|---|
| Embedded playbook oracles (6 scripts) | `logs/final/oracles.log` | exit 0 each; 105 tests |
| Validator unit tests (`tests/test_v5_lenient_receipts.py tests/test_v5_stage_ledger.py tests/test_v5_reference_ledger.py`) | `logs/lenient-validator-tests-final.log` (sha256 `0d7c2fcc7804f4c274b495a50da53fef4abc2a2ff68854673f6327a918961577`) | exit 0; 133 passed, 1 skipped, 0 failed (run after the last validator edit) |
| All 42 stages, first pass | `logs/stage-audit/`, `logs/stage-audit-summary.json` | see STAGE_MATRIX.md; failures found then were fixed |
| P2D-P4C exact manifest suites | `logs/stage-audit-r2/` | P2D 146/8 skipped, P3A 216/14, P3B 188, P3C 68/1, P4A 235, P4B 103, P4C 208/5+82/4+112; 0 failed |
| P6A-P6D exact suites | `logs/stage-audit-r2/` | P6A 52, P6B 148, P6C 50, P6D 79; 0 failed |
| P7/P8 exact suites (BEFORE wiring edits) | `logs/stage-audit-r2/`, `logs/stage-audit-r2-p78.log` | P7A 35, P7B 13, P7C 46, P8A 90/3, P8B 127, P8C 167, P8D 132/8, P8E 191/1, P8F 160; GPU/perf suites UNVERIFIED |
| P7D integration suite (after types fix) | `logs/stage-audit-r2/P7D.integration-tests.log` | 72 passed, 2 skipped |
| New-contract bundles | `logs/stage-audit-r2/*.new-contract.log` | P2D 17, P3A 31, P3B 5, P4B 19, P6 43, P7 29, P8 129 passed |
| Planner suites after the partition gate | (run in session, output not saved) | 108 passed in 6 files that import distributed_render; gate proven live by patching it out (corruption test fails) |
| React: lint, types:check, test:render-checks (216 PASS, 0 FAIL), build, verify:offline | `logs/final/npm_*.log` | all exit 0 |
| **Full non-GPU suite** | `logs/final/full-suite-not-gpu.log` | **exit 1; 52 failed, 4 errors, 9559 passed, 132 skipped** — see BLOCKERS.md |

Never run suites concurrently (one run hit WinError 145 on a shared temp dir). A full run takes ~12 minutes.

---

# Historical testing records (superseded)

# P2C test evidence at pause — 2026-12-20T22:10:41Z

The exact and expanded P2C suites passed before later association edits. Do not treat them as current-source verification. The selected-route patch has a newer focused result: `app/tests/test_selected_face_regression.py -q -p no:cacheprovider` through `V5_AGENT_HANDOFF/tools/run_pytest.py` → **24 passed**, exit 0. Pytest printed an ignored pyreadline destructor error after the summary; the process exit code remained zero. At pause, no shared suite was running by agent report, but Claude should verify live processes. Rerun the exact manifest suite once after relevant edits settle.

```powershell
G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\run_pytest.py app/tests/test_selected_face_regression.py -q -p no:cacheprovider
```

| Scope | Log | Result |
|---|---|---|
| Exact mandatory 11-file P2C identity suite | `docs/audits/2027-v5/evidence/logs/P2C-identity-tests-20261220T212729Z.log` | exit 0; 199 passed, 5 skipped, 1 warning, 14 subtests; baseline before latest fixes |
| Expanded focused P2C suite | `docs/audits/2027-v5/evidence/logs/P2C-coordinated-focused-20261220T212501Z.log` | exit 0; 489 passed, 5 skipped, 3 warnings, 17 subtests; baseline before latest fixes |
| Selected-face regression file, after single-person near-tie fix | command above; latest direct result not yet saved as a worktree evidence log | exit 0; 24 passed |

The independent review reports that the exact invocations are not embedded in the two saved logs. Use the canonical runner from the worktree and the command stored in the manifest when rerunning.

---

# Historical testing records — 2026-12-20 19:05 UTC (pause handoff)

Run from the worktree root (`G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`), never put Python310 on `PYTHONPATH`:

```powershell
G:\pinokio\api\roop-ultimate\app\env\Scripts\python.exe G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF\tools\run_pytest.py <paths> -q -p no:cacheprovider
```

## Latest verified stage & targeted logs (in worktree `docs/audits/2027-v5/evidence/logs/`)

| Log | Exit | Result | SHA-256 |
|---|---:|---|---|
| `P2A-detection-tests-20261220T185301Z.log` | `0` | `86 passed, 1 warning, 11 subtests passed` | `40b1cde7f61043eaf36358e2d6b750b51472ba9ad5ca1bec08321d9648879566` |
| `P2A-supplemental-20261220T184854Z.log` | `0` | `89 passed, 1390 subtests passed` | `6ee1631cdddad52a9de7b7a876d626a71be7f5ce1a1a7668b425d8f089fc5baa` |
| `P2B-alignment-tests-20261220T185230Z.log` | `0` | `162 passed, 1 warning, 265 subtests passed` | `832ec5c11865d26a17018db8256babeac87e8c14b765bc25e75e06e893b95333` |
| `P2B-supplemental-20261220T185301Z.log` | `0` | `47 passed, 1 warning, 5 subtests passed` (includes `tests/test_angles.py`) | `9d3e8054fa67888c0c3ec8bc87ce2f932a2ff7992bc8509461e71d8d22498bdf` |
| `P2C-identity-tests-20261220T185911Z.log` | `1` | `2 failed, 183 passed, 5 skipped, 1 warning, 6 subtests passed` (regressions in `test_swap_identity_isolation.py`) | `a5970e41fe1c3cba739f95b3a2388806fba4969488958a73d9cf552a898158a6` |
| `P2D-ownership-tests-20261220T185911Z.log` | `0` | `145 passed, 8 skipped, 1 warning` | `652d75dfc37c0a1ec2d1f4b3b327e0a61881bdab0bccaa1d8559a3ae4684e77d` |
| `P3B-compositor-tests-20261220T185911Z.log` | `1` | `1 failed, 187 passed, 1 warning` (regression in `test_mouth_custody.py`) | `f30976590a30b4fd2561ca065d98cc4a8504c4891affac38775a1f1eab1fc1fd` |

Other verified checks from this session:
- `tests/test_stage9_temporal_tracking.py app/tests/test_auto_angles_intake.py`: exit `0`, `38 passed in 0.59s`.
- `scripts/verification/check_api_mock_parity.py`: exit `0` (`backend routes 214 | mock routes 164`).
- `react-ui-v2`: `lint` (`0`), `types:check` (`0`), `test:render-checks` (`0`), `build` (`0`, 454 ms), `verify:offline` (`0`, 198 files). `typecheck`, `atier:check`, `verify:atier` fail because `typescript` is not installed in `node_modules`.
- Unpiped validator: `py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .` → exit `0`, `valid=true`, `errors=0`, `warnings=137`, `next_stage=P2C`.

## Full suite status

- Antigravity's fresh background full-suite run (`task-1233`, started `18:49:29Z`) was **cancelled cleanly on pause**; no complete post-`P2C/P2D/P3B` full-suite log exists yet.
- Latest completed full-suite log (`logs/full-suite-20261220-handoff.log`, summarized in `logs/full-suite-20261220-handoff-summary.txt`, mixed snapshot while edits occurred):
  `74 failed, 9275 passed, 155 skipped, 4 deselected, 9 xfailed, 8 warnings, 44 errors, 2792 subtests passed in 1117.31s (0:18:37)`, `EXIT=1`.
- Previous full run (`logs/full-suite-20261220-after-fixes.log`): `104 failed, 8892 passed, 172 skipped, 58 errors` in `14 min 16 s`.
