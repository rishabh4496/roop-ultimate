# V5 P7D Support Matrix

**Evidence cutoff:** 2026-12-21 (post-fix P7D verification). This matrix records target profiles, verified local non-GPU evidence, and explicit `UNVERIFIED` gaps. It is a pre-optimization preflight record, **not** final release certification (final qualification occurs inside P8G).

## Platform and provider support

| Platform or device | Intended support profile | Current evidence status | Scope and limits |
|---|---|---|---|
| Windows x64, CPU-only CI | Primary automated baseline (`python -m compileall`, non-GPU Python suite, P7D integration suite, V2 build/lint/offline/render checks). | **Local non-GPU baseline verified with explicit residuals.** `compileall` exit `0`; exact P7D integration suite **97 passed, 3 skipped, 0 failed** (exit `0`); HEAD & worktree update manifest checks exit `0`; V2 `lint`, `types:check`, `build`, `verify:offline`, `test:render-checks` exit `0`. Full non-GPU Python suite: **9,734 passed, 36 failed, 4 errors, 127 skipped, 464 deselected, 2 xfailed** (exit `1`; down from 178 failed / 9,579 passed pre-fix). | Remaining 40 items are 4 P1A `BLOCKED_UNKNOWN` setup errors (`scrfd_10g_bnkps`), 1 missing `kornia`, 9 missing worktree ONNX/detector-weight failures (`test_bench` x5, `test_recognition_pipeline`, `test_stage0_benchmark`, `test_benchmark_runner` x2), 2 pre-P7A fixture vs P7A-safeguard items, and 24 other base/WIP/v5-ratchet items (incl. `test_exception_visibility` flagging new broad handlers in v5 files and `test_phase_harness_contracts` flagging 67 modules lacking `load_tests`). V2 `typecheck`/`atier:check`/`verify:atier`/`test:e2e` exit `1` (missing root `typescript`/`tsx`). CPU CI is **not** GPU, model, live-backend, or device evidence. |
| Windows x64, NVIDIA RTX 4070 Desktop, 12 GB | First-class owner target. `AGENTS.md`: 31.7 GB RAM, 2/2/2 pools (11.5–15.5 GB tier), 4096 MB stabilization cap. | **UNVERIFIED in this P7D checkpoint.** | Keep per-model precision per `PRECISION_POLICY.md`; mixed precision is 4070-specific. Do not copy older session numbers or CPU results. |
| Windows x64, NVIDIA RTX 3060 Laptop, 6 GB | Separate first-class owner target. `AGENTS.md`: 15.8 GB RAM, 0/0 pools, global GPU guard, 1536 MB stabilization cap, preserved laptop look settings. | **UNVERIFIED in this P7D checkpoint.** | TensorRT is not admitted on this device; TensorRT precision arms are inert. Do not substitute desktop 3060 or 4070 results. |
| Windows AMD / DirectML | Optional platform/provider path. | **UNVERIFIED.** | Requires platform-native smoke and performance run recording actual active provider and fallback. |
| Linux NVIDIA | Optional platform/provider path. | **UNVERIFIED.** | Requires Linux-native installation/runtime checks and provider evidence. |
| Linux AMD / ROCm or AMD provider paths | Optional platform/provider path. | **UNVERIFIED.** | Requires platform-native package/ABI and runtime smoke. |
| macOS / CoreML and other providers | Optional platform/provider path. | **UNVERIFIED.** | Requires native smoke and performance measurements. |
| Multi-GPU or other NVIDIA devices | Not a blanket support promise. | **UNVERIFIED.** | Requires separate device/workload receipt with matching profile identity. |

## Capability and release boundaries

| Capability | Support statement |
|---|---|
| Model/provider/precision | Admission is model- and provider-specific per `PRECISION_POLICY.md`. Installed provider != admitted precision. |
| Models and assets | Governed by `app/artifact_registry.json` and runtime admission. `scrfd_10g_bnkps` remains `BLOCKED_UNKNOWN` (P1A); strict-free admission refuses it. |
| V2 UI | Local `lint`, `types:check`, `build`, `verify:offline`, and `test:render-checks` passed (exit `0`). `typecheck`, `atier:check`, `verify:atier`, and mock `test:e2e` remain `UNVERIFIED` due to missing root `typescript`/`tsx` (root offline `npm ci` misses `ws@8.21.3`). |
| Live backend and authorized media | **UNVERIFIED** (`npm run test:e2e:live` not executed; no authorized real-media clip run). |
| Fresh install, update and rollback | **UNVERIFIED on clean hosts.** Local unit/integration tests pass (97/0/3); production publisher trust store/key/origin is not provisioned and fails closed. |
| Provenance | P7B install-local Ed25519/JCS detached receipt checks pass in synthetic unit/route tests; real completed-job PNG/video signing end to end remains **UNVERIFIED**. |

## P7D evidence logs and SHA-256

- `docs/audits/2027-v5/evidence/P7D-compileall-20261221-p7d-fix.log` — exit `0`, SHA-256 `c1e97067c5f479a44a6f57297a0a8f87a59d181c3c529910f8bf059094bc3abb`
- `docs/audits/2027-v5/evidence/P7D-integration-20261221-p7d-fix.log` — exit `0`, **97 passed, 3 skipped, 0 failed**, SHA-256 `7497d264161719861d84b208b1a6d0578fb199be597cb4884b77d73f17b8e70c`
- `docs/audits/2027-v5/evidence/P7D-update-manifest-check-20261221-p7d-fix.log` — exit `0/0`, SHA-256 `ec3a7e3f22ebc41799547d5c0859afca327d0185e9ed9c8d4c52057e1ed52ddb`
- `docs/audits/2027-v5/evidence/P7D-react-gates-20261221-p7d-fix.log` — SHA-256 `da9961abb1499a804e7f64ba67cc3197d0edb3156d39e84cc9e5d3f32a3d99d2`
- `docs/audits/2027-v5/evidence/P7D-python-nongpu-20261221-p7d-fix.log` — exit `1`, **9,734 passed, 36 failed, 4 errors, 127 skipped, 464 deselected, 2 xfailed**, SHA-256 `544e04561600e087922afe4a49acd2dc404d18e0eddb91d043cf3b2f9fd43dd4`
- Readiness receipt: `docs/audits/V5_READINESS_RECEIPT.md`
