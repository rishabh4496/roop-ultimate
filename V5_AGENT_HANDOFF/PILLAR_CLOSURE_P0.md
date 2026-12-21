# Pillar P0 closure re-check, 2026-12-21 (current evidence; receipts and ledger NOT rewritten)

The P0A-P0D receipts are hash-bound history. They were PASS_WITH_LIMITS mainly because torch, uvicorn and node deps were absent. Those are present now, so the same commands were re-run. Logs are in logs/final2/.

| Old limit | Command | Result now | Log (sha256 prefix) |
|---|---|---|---|
| P0A/P0B app collection: 161 errors | cd app; pytest --collect-only -q | exit 0, 8879 collected | p0-app-collect.log 380962157d528d83 |
| P0D API-access: uvicorn missing | pytest app/tests/test_api_access.py | 37 passed, 1 skipped | p0-api-access.log 2e9a953caedd1038 |
| P0D legacy import: torch missing | pytest tests/test_core_import_surface.py | 6 passed | p0-legacy-import.log b2a209b8fa9d868b |
| P0B/P0D root typecheck | npm run typecheck | exit 0 | p0-root-typecheck.log 7a8a4296e9784e62 |
| P0B/P0D v2 lint | npm --prefix react-ui-v2 run lint | exit 0 | p0-v2-lint.log 362370fb9e2f37dc |
| P0B/P0D v2 build | npm --prefix react-ui-v2 run build | exit 0 | p0-v2-build.log 993d58a2fd5360de |
| P0B/P0D v2 offline | npm --prefix react-ui-v2 run verify:offline | exit 0 | p0-v2-offline.log abc1082b71479b15 |
| Full non-GPU suite | pytest -m "not gpu" | 9777 passed, 0 failed | full-suite-not-gpu-r5.log |

## Still open in P0 (cannot be closed locally)
- P0C.QUALITY-METRICS (UNVERIFIED): needs an authorized real-media regression benchmark. The worktree has no admitted buffalo_l bundle, so the benchmark cannot run.
- P0C.RUNTIME-LIMITATIONS: collection part is closed above; the benchmark part needs the same weights.
- P0D clean-install: needs a clean host.
- GPU suite r1 (logs/final2/gpu-suite-r1.log): 301 passed, 33 failed, 62 errors, 62 skipped. Causes: PyAV missing (31), private fixture app/facesets/anushree.png absent from the worktree (22), model weights absent from the worktree app/models (rest), kornia missing. One real bug found and fixed: TrajectoryCache.build left every pose NaN (now solved with head_pose_from_kps).

## P0A read-only re-verification, 2026-12-22 (receipt and ledger NOT rewritten)
Checked on worktree `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027` at `HEAD` `86741c7dea0b06dac7cf3445ed7c06f34de75af6` (`ci/fix-failures`, clean working tree); `docs/audits/2027-v5/P0A.json` (`79816890613cc96412661ff008edd1216e1979f4dc2fa46f3c8ed74fe849171d`, `PASS_WITH_LIMITS`), `stage-ledger.json`, and `docs/audits/UPGRADE_CONTRACT.md` preserved untouched.

| Check | Exact command | Result | Exit |
|---|---|---|---|
| API/mock parity | `.\portable\runtime\venv\Scripts\python.exe scripts\verification\check_api_mock_parity.py --report` | `backend routes 218 \| mock routes 165 \| frame keys backend 59 / mock 19`, `backend routes with no mock: 65`, `[parity] OK` | 0 |
| Parity unit suite | `$env:PYTHONPATH="C:\Users\rishr\AppData\Local\Temp\roop-v5-test-deps-p7b-rerun-20261221"; .\portable\runtime\venv\Scripts\python.exe -m pytest app/tests/test_check_api_mock_parity.py -q -p no:cacheprovider` | `21 passed in 1.90s` | 0 |
| V1 provider benchmark E2E | `npm --prefix react-ui run test:e2e -- e2e/provider-benchmark.spec.js` | `4 passed (4.4s)` (`react-ui/mock-server/server.ts:2654` now serves `POST /api/settings/benchmark_threads`) | 0 |
| Ledger validator (read-only) | `.\portable\runtime\venv\Scripts\python.exe scripts\verification\validate_v5_stage_ledger.py docs\audits\2027-v5\stage-ledger.json --root .` | `valid: false`, `next_stage: "P0A"`, 0 P0A receipt errors; 200 ownership errors from committed `ci/fix-failures` / `V5_AGENT_HANDOFF/*` paths vs `0a15811` ledger | 1 |
| Update manifest | `.\portable\runtime\venv\Scripts\python.exe tools\gen_update_manifest.py --check` / `--check-working-tree` | `--check` passed; `--check-working-tree` failed (Windows CRLF working-tree hashes vs LF committed blobs) | 0 / 1 |

- **Superseded P0A note:** `POST /api/settings/benchmark_threads` is now implemented in `react-ui/mock-server/server.ts:2654` (matching `app/api.py:2128` and `react-ui/src/components/faceswap/ProviderBenchmark.jsx:43`) and covered by `react-ui/e2e/provider-benchmark.spec.js`, superseding the old `199/164` missing-POST finding in `P0A.md`, `UPGRADE_CONTRACT.md`, and `P0A-reverify-api-mock-parity.log`.
- **Disposition:** `PASS_WITH_LIMITS` (read-only with respect to app behavior). Unchanged P0 collection (`8,879` collected) and earlier P0 checks reused from `logs/final2/`; full non-GPU suite (`r7`/`r8` exit 139 crash), GPU/live-media/RTX 3060/clean-host checks, and full V1/V2 live E2E remain `UNVERIFIED` / `NOT_RUN`.

## P0B read-only re-verification, 2026-12-22 (receipt and ledger NOT rewritten)
Checked on worktree `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027` at `HEAD` `86741c7dea0b06dac7cf3445ed7c06f34de75af6` (`ci/fix-failures`, clean working tree); `docs/audits/2027-v5/P0B.json` (`2c0a13290c432d135de44fcfcebbd6c23f144a32c05e9cdad8bc66ee18f20f28`, `PASS_WITH_LIMITS`) and `stage-ledger.json` preserved untouched. No tracked files deleted (`SAFE_DELETE` = `[]`, `MIGRATE_THEN_REMOVE` = `[]`, `PROPOSE_REMOVE_PENDING_APPROVAL` = `react-ui/src/assets/react.svg`, `react-ui/src/assets/vite.svg`; `react-ui/`, `react-ui-v2/`, `web_ui/`, `app/ui/`, and launchers remain `KEEP`).

| Check | Exact command | Result | Exit |
|---|---|---|---|
| P0B unit/cleanup/API anchors | `(cd app; $env:PYTHONPATH="C:\Users\rishr\AppData\Local\Temp\roop-v5-test-deps-p7b-rerun-20261221"; ..\portable\runtime\venv\Scripts\python.exe -m pytest tests/test_cleanup_script.py tests/test_ui_api_surface.py tests/test_api_schema_parity.py -q -rs -p no:cacheprovider)` | `46 passed, 3 skipped in 6.97s` (3 symlink `[WinError 1314]` skips; junction & hardlink tests passed) | 0 |
| Cleanup CLI help | `(cd app; ..\portable\runtime\venv\Scripts\python.exe ..\scripts\cleanup.py --help)` | Printed usage and all 13 target names | 0 |
| Pytest markers | `(cd app; ..\portable\runtime\venv\Scripts\python.exe -m pytest --markers)` | Declared `@pytest.mark.perf` and `@pytest.mark.gpu` | 0 |
| Root typecheck | `npm run typecheck` | `tsc --noEmit -p tsconfig.json` clean | 0 |
| V2 lint | `npm --prefix react-ui-v2 run lint` | `0 warnings and 0 errors` (200 files) | 0 |
| V2 build | `npm --prefix react-ui-v2 run build` | Built `dist/` in 548ms (679 modules) | 0 |
| V2 offline verify | `npm --prefix react-ui-v2 run verify:offline` | Scanned 214 files (34 in `dist/`), no external URL | 0 |
| Launcher syntax | `node --check start.js; node --check start_react.js; node --check start_legacy.js; node --check pinokio.js` | All 4 syntax valid | 0 |

- **Disposition:** `PASS_WITH_LIMITS`. Symlink-privilege tests (`[WinError 1314]`), live launcher/route startup (`verify:atier`, `test:e2e:live`), and same-fixture baseline benchmark (`python run.py --benchmark --benchmark-mode regression`) remain `UNVERIFIED` / `NOT_RUN`.

## P0C read-only re-verification, 2026-12-22 (receipt and ledger NOT rewritten)
Checked on worktree `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027` at `HEAD` `86741c7dea0b06dac7cf3445ed7c06f34de75af6` (`ci/fix-failures`, clean working tree); `docs/audits/2027-v5/P0C.json` (`e597b4b35dde77a2d026921c1cf6ef9f6567d58b5d0ec3d1a831aacf272818db`, `PASS_WITH_LIMITS`) and `stage-ledger.json` preserved untouched.

| Check | Exact command | Result | Exit |
|---|---|---|---|
| V5 standalone reference oracles (6 blocks) | `.\portable\runtime\venv\Scripts\python.exe docs\audits\2027-v5\evidence\P0C-reference-runner.py roop_ultimate_2027_master_upgrade_playbook_v5.md` | `105` tests OK (`V5_MATH_PY` 51, `V5_LEDGER_PY` 15, `V5_LICENSE_PY` 9, `V5_QUALITY_PY` 13, `V5_UI_PY` 6, `V5_PERF_PY` 11) | 0 |
| P0C corpus, oracle & ledger suite | `$env:PYTHONPATH="C:\Users\rishr\AppData\Local\Temp\roop-v5-test-deps-p7b-rerun-20261221"; .\portable\runtime\venv\Scripts\python.exe -m pytest tests/test_v5_reference_math.py tests/test_v5_reference_ledger.py tests/test_v5_reference_license.py tests/test_v5_reference_quality.py tests/test_v5_reference_ui.py tests/test_v5_reference_performance.py tests/test_v5_stage_ledger.py tests/test_v5_lenient_receipts.py tests/test_v5_stage_manifest_contract.py tests/test_p0c_synthetic_corpus.py app/tests/test_p0c_quality_metrics.py -q -rs -p no:cacheprovider` | `312 passed, 1 skipped in 9.84s` (1 symlink skip in `test_v5_stage_ledger.py:1491`) | 0 |
| App test collection | `(cd app; $env:PYTHONPATH="C:\Users\rishr\AppData\Local\Temp\roop-v5-test-deps-p7b-rerun-20261221"; ..\portable\runtime\venv\Scripts\python.exe -m pytest --collect-only -q -p no:cacheprovider)` | `8940 tests collected in 14.04s`, 0 collection errors | 0 |
| Regression benchmark (`run.py --benchmark --benchmark-mode regression`) | `NOT_RUN` | `app/artifact_registry.json` has `0 STRICT_FREE` entries (`103 BLOCKED_UNKNOWN`, `15 BLOCKED_INCOMPATIBLE`, `8 CANDIDATE`) and no authorized real-media fixture | - |

- **Disposition:** `PASS_WITH_LIMITS`. Real-media regression benchmark, >=600-frame AB/BA quality gate, GPU runs, and `test_v5_stage_ledger.py:1491` symlink case remain `UNVERIFIED` / `NOT_RUN`.

## P0D read-only re-verification, 2026-12-22 (receipt and ledger NOT rewritten)
Checked on worktree `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027` at `HEAD` `86741c7dea0b06dac7cf3445ed7c06f34de75af6` (`ci/fix-failures`, clean working tree); `docs/audits/2027-v5/P0D.json` (`d11dd2040da003d4d1b2a5ccf61a70e61c48356be48d9e0a29f82cddf665d186`, `PASS_WITH_LIMITS`) and `stage-ledger.json` preserved untouched. Note: CI [.github/workflows/ci.yml](file:///G:/pinokio/api/roop-ultimate/.worktrees/feat-roop-ultimate-2027/.github/workflows/ci.yml) now runs `react-ui`, `typecheck`, `python-light` (Ubuntu+Windows), `python-p1b-admission`, and `react-ui-v2` (lint, typecheck, `types:check`, `atier:check`, build, `verify:offline`, `test:render-checks`, mock `test:e2e`; `verify:atier` stays local-only for `:7860`).

| Check | Exact command | Result | Exit |
|---|---|---|---|
| P0D Python integration/API-access/import suite | `$env:PYTHONPATH="C:\Users\rishr\AppData\Local\Temp\roop-v5-test-deps-p7b-rerun-20261221"; .\portable\runtime\venv\Scripts\python.exe -m pytest app/tests/test_default_client_capability.py app/tests/test_capability_memo.py app/tests/test_safe_paths.py app/tests/test_api_schema_parity.py app/tests/test_api_access.py tests/test_core_import_surface.py -q -rs -p no:cacheprovider` | `94 passed, 4 warnings in 31.96s` (0 skipped; closes prior `uvicorn`/`torch` collection gaps) | 0 |
| Settings codegen parity | `.\portable\runtime\venv\Scripts\python.exe tools\gen_settings.py --check` | `generated settings files are up to date` | 0 |
| V2 typecheck / generated contracts / render checks | `npm --prefix react-ui-v2 run typecheck`, `types:check`, `atier:check`, `test:render-checks` | All passed (`types.generated.ts` & `controls.generated.json` current) | 0 |
| Patch hygiene | `git diff --check` | Clean | 0 |
| Host GPU/runtime probe (no model load) | `nvidia-smi --query-gpu=...`, `ffmpeg -version`, `torch`/`onnxruntime` provider probe | RTX 4070 `12282 MiB` (9583 MiB free), driver `621.40`, FFmpeg `8.1.2`, `torch 2.7.0+cu128` (`cuda True`), `ort 1.23.2` (`TensorrtExecutionProvider`, `CUDAExecutionProvider`, `CPUExecutionProvider`) | 0 |
| Clean-install sandbox / live backend / RTX 3060 | `NOT_RUN` | Clean-host sandbox install, `verify:atier` / `test:e2e:live` (`:7860`), and physical RTX 3060 Laptop remain `UNVERIFIED` | - |

- **Disposition:** `PASS_WITH_LIMITS` (closes local `P0D.API-ACCESS`, `P0D.LEGACY-IMPORT`, and `P0D.UI-BUILD` test/build checks; clean-host install, live backend `:7860`, and RTX 3060 remain `UNVERIFIED`).
