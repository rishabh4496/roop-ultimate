# Paused ROOP Ultimate V5 checkpoint — P7D

**Checkpoint time:** 2026-12-21 09:38 UTC  
**Task state:** paused at P7D. Do not resume app implementation until the user resumes the task. This file is the current checkpoint authority and supersedes older “live” sections in this folder.

## 1. Workspace and preservation

- Repository root: **G:\pinokio\api\roop-ultimate**
- Product worktree: **G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027**
- Handoff folder: **G:\pinokio\api\roop-ultimate\V5_AGENT_HANDOFF**
- Branch: **feat/roop-ultimate-2027**
- HEAD: **0a1581153bab653d8c7257df8d6b3fd2736d8c83**
- Worktree status entries at checkpoint: **859** (modified plus untracked, including all accumulated feature work). Preserve every entry.
- Nothing was committed, pushed, reset, cleaned, stashed, or deleted.
- Child agents active: **0**. The user’s current maximum is **4 active child agents per task**. Check the live list before using any; no agents are working while paused.
- The local progress dashboard is available at **http://127.0.0.1:8765/**. Its source and status data are under **V5_AGENT_HANDOFF/progress-dashboard/**.

All product code belongs in the feature worktree. Handoff documents belong in the parent repository’s V5_AGENT_HANDOFF directory. Keep these two locations distinct.

## 2. Authoritative requirements and stage state

Read the current root lenient playbook before resuming:

- **G:\pinokio\api\roop-ultimate\roop_ultimate_2027_master_upgrade_playbook_v5.md**
- SHA-256: **95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b**
- Pinned 42-stage manifest SHA-256: **ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39**

The root lenient edition is authoritative. Do not substitute archived strict playbooks or older prompts. Read AGENTS.md and its companion policies before touching governed app code; use the V5 playbook’s lenient rules for stage gates. Keep rights, consent, integrity, access-control and failure-handling safeguards intact.

The whole-prefix ledger was validated after P7C binding:

- Result: **valid=true**, **0 errors**, **146 warnings**
- Accepted prefix: **34 / 42**
- Next stage: **P7D**
- Stored and computed next stage agree.
- Ledger SHA-256: **dc799186faaebfe6af1842a756f9eca460b234ce79b1048a95c268c8b688df8d**
- P7C receipt SHA-256: **0c87eb89a9cc470a4d2f20a35e06845bd2fe4345f4c97d3cbb1512003526fb1a**

Accepted stage IDs are P0A–P0D, P1A–P1G, P2A–P2D, P3A–P3C, P4A–P4C, P5A–P5F, P6A–P6D, and P7A–P7C. Their ledger status is valid under the lenient validator. The 146 warnings record inherited source/evidence hash drift and unowned paths; they do not prove every earlier stage was freshly rerun in this session.

**P7D is the next stage and has no acceptance receipt. P8A–P8G have not been started or accepted in this checkpoint.** Do not begin or bind P8 before P7D is accepted. The old readiness receipt at worktree path docs/audits/V5_READINESS_RECEIPT.md is stale and is not evidence for the current checkpoint.

## 3. P7C — accepted PASS_WITH_LIMITS

P7C was independently reviewed and bound using the repository’s lenient binder. The binder reported valid=true, no errors, next_stage=P7D, 146 warnings, and moved one P7C deferred path. The P7D docs/development/CONTRIBUTING.md deferral remains in the ledger.

### Verified P7C evidence

| Check | Result | Evidence path in product worktree | SHA-256 |
|---|---:|---|---|
| Manifest-pinned updater tests | 75 passed, 1 skipped, 0 failed | docs/audits/2027-v5/evidence/P7C-required-update-tests-final-20261221-resume.log | 04bcb7f021a24b8ac4ba85b5f7c3ea95b1af96e15ce15aeb0f80045238aace6d |
| Update lock, project checkpoint and queue tests | 72 passed, 0 skipped, 0 failed | docs/audits/2027-v5/evidence/P7C-admission-lock-project-queue-final-20261221-resume.log | fd0932847f5bd520361556665633512a19abfad6619e936c532ec0b0eae094e3 |
| Declared-input SBOM tests | 9 passed, 0 failed | docs/audits/2027-v5/evidence/P7C-sbom-tests.log | cd4f526f50523b4697ab0ccdb29938deaf4039abe5be0f9f14fad66aa9262e4f |
| Generated manifest checks | HEAD and working tree checks passed | docs/audits/2027-v5/evidence/P7C-manifest-checks-final-20261221-resume.log | b4d200f7d4bf78bd2d784dc899ffd9165fb6b7db21529d81a222f1cde671dc34 |
| Pinokio JS syntax and git diff checks | both passed | docs/audits/2027-v5/evidence/P7C-launcher-diff-check-final-20261221-resume.log | 0e0d7b8a8d2c8387924e060d4d3f9e4aeadedec29e07e893428a146ecb1b3e30 |
| Independent review | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/reviews/P7C-independent-review-20261221.md and .json | MD 67491c86707c00880c7dc71402a7891db0ff2525114cdd11395b5561ede9923b; JSON 80166c573da7ad4f10c44768c953b886e5d0d934219874609c88371d83eed699 |

Implementation evidence covers signed candidate admission and fail-closed trust handling, transaction and rollback recovery, runtime update admission leases, Pinokio update ordering, generated release manifest and declared-input SBOM.

### P7C limits carried forward

- No production publisher trust store/key/origin is provisioned. Publisher verification fails closed. A real clean-host update and rollback were not run; those remain UNVERIFIED.
- The SBOM covers declared Python/npm inputs and registry-declared model-rights entries. It does not establish installed/native dependency closure, verified model bytes, vulnerability scanning, or a complete license audit.
- The deprecated Gradio callback does not have a callback-specific update-fence integration test.
- app/roop/core.py has a duplicate unguarded benchmark dispatch outside the normal guarded run.py CLI path reviewed for this stage. Direct core.run invocation remains a residual.
- The pinned manifest has allow_unverified=false on the clean-host check. The independent reviewer inspected the lenient binder/validator dispatch and confirmed this field does not reject the current lenient receipt. The pinned manifest was preserved.
- Full review findings and rationale are in the linked P7C review; do not widen any of these claims.

## 4. P7D — current incomplete gate

### Required full non-GPU Python command

From the product worktree, the portable Python environment ran:

~~~text
portable/runtime/venv/Scripts/python.exe -m pytest -m "not gpu" -q -p no:cacheprovider -rfE
~~~

The test process used PYTHONPATH=C:\Users\rishr\AppData\Local\Temp\roop-v5-test-deps-p7b-rerun-20261221. Result: **178 failed, 9,579 passed, 140 skipped, 464 deselected, 2 xfailed, 10 warnings, 4 errors; exit 1; 11:37 elapsed**. This is a failing run, not P7D acceptance evidence.

- Primary log: worktree docs/audits/2027-v5/evidence/P7D-python-nongpu-final-20261221-resume.log
- Handoff copy: logs/full-suite-P7D-not-gpu-20261221T0924Z.log
- SHA-256 for both copies: **631052c214825fd777e8d1e14def6fe426f18ecb07fcc26b5b520a5294a5e1b1**
- Exact failed and error node IDs, grouped counts, and the four error details are in **P7D_FAILURE_TRIAGE.md**.

The four setup errors are all in face_engine/tests/test_pipeline.py. The fixture calls registry.ensure("scrfd_10g_bnkps"); strict-free artifact admission rejects the model because its P1A rights disposition is BLOCKED_UNKNOWN. Do not weaken rights admission or pretend these tests passed. Decide whether tests should be explicitly skipped when the model is not rights-qualified, or whether an authorized fixture is available; keep the policy unchanged unless evidence and the playbook support a change.

The broad run’s 178 failures span queue/batch, updater, identity, project/export, benchmark, UI contract, ledger validation and other existing suites. A few isolated focused runs pass while the broad run fails. The inherited GIT_CONFIG_* environment was not cleared for this full run; P7C’s exact focused test run did clear inherited GIT_CONFIG_* values. This is a possible test-environment factor for Git-related failures, not an attribution for all 178 failures. Reproduce and classify failures before changing code or test expectations.

### Exact P7D required commands from the pinned stage manifest

Run from the worktree root unless stated otherwise. Record each exact command, exit code, counts and log hash. The local Python and integration gates require zero failures; skips need a recorded reason.

| Gate | Required command |
|---|---|
| P7D.python-tests | python -m pytest -m "not gpu" -q -p no:cacheprovider -rfE |
| P7D.integration-tests | python -m pytest app/tests/test_backend_serves_ui_v2.py app/tests/test_ui2_integration.py app/tests/test_ui2_readiness_glue.py tests/test_ui_v2_api_contract.py app/tests/test_update_manager.py app/tests/test_update_health.py -q |
| P7D.react-gates | From react-ui-v2: npm ci && npm run lint && npm run typecheck && npm run types:check && npm run atier:check && npm run verify:atier && npm run build && npm run verify:offline && npm run test:render-checks && npm run test:e2e |

The playbook also lists python -m compileall -q app face_engine and distinguishes mock E2E from live E2E. Required artifacts include CI Python/backend, CI UI, device support matrix, readiness receipt and independent review. Hardware can remain UNVERIFIED under the P7D lenient gate; the current manifest does not allow Python/UI/readiness checks to be marked UNVERIFIED instead of running available local commands.

### Other P7D evidence, with limits

| Check | Observed result | Evidence / limitation |
|---|---|---|
| Python compileall | passed | docs/audits/2027-v5/evidence/P7D-compileall-20261221-resume.log; SHA-256 c1e97067c5f479a44a6f57297a0a8f87a59d181c3c529910f8bf059094bc3abb |
| Guardrail pure non-GPU tests | 4 passed, 7 deselected, 3 numerical warnings | docs/audits/2027-v5/evidence/P7D-guardrails-nongpu-20261221T085803Z.log; SHA-256 804fe278945cf1348b73752dc62d83d335e57c2e8b2d1a4c62f79a4ffb567472 |
| Detector CPU-focused tests | 14 passed, 12 deselected | docs/audits/2027-v5/evidence/P7D-angle-resilience-cpu-20261221T091000Z.log; SHA-256 50cbda2feb2cffcbb88b56d9bc63ee3b6fa9d63f76e08f7fd2a8256c343ddc57. A temporary in-memory Kornia stub was used; GPU, weights, and live detector integration remain unverified. |
| UI API contract file, isolated | 7 passed | docs/audits/2027-v5/evidence/P7D-ui-api-contract-final-20261221-resume.log; SHA-256 eebb558e784ffbcdf7296545826aaedb5d32b6538bb89c4d835a60b903514cff. The broad suite still has four failures from this file, so order/environment interaction is unresolved. |
| Consent fixture focused cases | 3 passed | docs/audits/2027-v5/evidence/p7d-consent-contract-20261221-142740.log; SHA-256 bb666745d9ec09e7a7524ca13898b85bfd2073f28bfba9b7919971b39e0436f2 |
| React V2 offline recheck | lint, generated type-contract check, build, offline and render checks passed; typecheck, ATier, verify:ATier and mock E2E failed because root TypeScript/tsx dependencies are missing | docs/audits/2027-v5/evidence/P7D-react-offline-recheck-20261221T0906Z.log; SHA-256 a92237f4e35426032ee583fc3ca3c2816f7d6d9a2e531a56538f2e9ae8fc28cf. No network dependency installation was done. |
| V2 npm install | offline npm ci succeeded, 67 packages | docs/audits/2027-v5/evidence/P7D-offline-npm-ci-20261221T084100Z.log; SHA-256 79e02bc8de263a7e7e97d5809794d736566a7f633ee0de0881b14b06732a3699 |
| Root npm install | offline npm ci failed because ws@8.21.3 was missing from cache | docs/audits/2027-v5/evidence/P7D-root-offline-npm-ci-20261221T084300Z.log; SHA-256 360ec48f8891fa3c7dd17ceb27e36dcc08122c2a5d5ebf86aa7ffc4765cab25f |
| P7D support matrix | current capability and platform evidence recorded; P7D not accepted | worktree docs/audits/2027-v5/P7D-support-matrix.md |

An earlier P7D integration run reported 91 passed, 3 skipped, 3 failed; it predates the current consent-fixture fix and is historical. The isolated 7-pass file is not a substitute for rerunning the exact combined integration command. Old collection failures and failed attempts stay in the evidence directory as history, not as current acceptance evidence.

## 5. Immediate resume sequence

1. Re-read AGENTS.md, PRECISION_POLICY.md, CUDA_EXECUTION_POLICY.md, the complete root lenient playbook, this checkpoint, P7D_FAILURE_TRIAGE.md, and the current ledger/validator output. Follow AGENTS Part 1’s session-start protocol: read the newest media-directory RECODE_STATUS.md when its location is known, plus the newest two docs/SESSION_LOGS.md entries, docs/PHASE_HANDOFF.md and docs/FINAL_VALIDATION_MATRIX.md before making performance claims.
2. Confirm the worktree path, branch, HEAD, all dirty entries, current playbook hash, and current child-agent count. Preserve every dirty file.
3. Triage the exact 178 failed IDs and four setup errors. Re-run small, relevant groups serially. Identify order-dependent failures, genuine source regressions, stale test assumptions, dependency gaps and rights-blocked model cases separately. Inspect the inherited GIT_CONFIG_* environment for Git-related tests and reproduce those with a clean per-process environment; do not change global Git settings.
4. Keep strict-free artifact admission, user consent, and production safety controls intact. Do not mark model-dependent tests skipped or relax gates simply to produce a green run. Use only a disposition supported by the root lenient playbook and rights records.
5. Fix confirmed source/test-environment defects, then run the exact P7D gate commands after final edits. Rerun the combined UI/backend/update integration command after the consent fixture fix. Keep dependency-limited TypeScript/ATier/E2E, GPU, model-weight, clean-host, live-media and device checks UNVERIFIED where unavailable.
6. Regenerate current support/readiness evidence, obtain independent P7D review, bind P7D only when the accepted lenient evidence supports it, then validate the ledger. Do not start P8 until the validator confirms the next stage is P8A.
7. Update this folder and dashboard after each accepted stage. No commit or push is authorized by this pause checkpoint.

## 6. Files that are current and files that are stale

Current and authoritative:

- This checkpoint: **PAUSED_CHECKPOINT_20261221_P7D.md**
- Failure index: **P7D_FAILURE_TRIAGE.md**
- Current prompt: **NEXT_AGENT_PROMPT.md**
- Generated handoff state: **SNAPSHOT.json**, **LEDGER_VALIDATION_CURRENT.json**, **STAGE_MATRIX.md**
- Dashboard state: **progress-dashboard/status.json**
- Product ledger and receipts: worktree docs/audits/2027-v5/stage-ledger.json and P7C.json

Older entries remain in the handoff folder for traceability. Any older statement saying P7C is unbound, the ledger is invalid, P7D is at collection-error-only state, or workers are active is historical and superseded by this checkpoint. Do not delete historical evidence. Update current headers when resuming.

### This checkpoint’s own boundaries

No application code was changed in this pause. The only product-worktree mutation was evidence-backed P7C receipt/ledger binding through the approved lenient binder; handoff copies and status records were updated separately. The full suite was not rerun during checkpoint writing. Hardware/GPU, live-media, live-update, clean-host, full install, and publisher trust remain unverified.
