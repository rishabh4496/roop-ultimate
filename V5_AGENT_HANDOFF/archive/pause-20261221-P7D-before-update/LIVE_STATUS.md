# Live status — 2026-12-21 08:53 UTC

This is the current handoff authority. The only playbook to follow is the root lenient playbook at `G:\pinokio\api\roop-ultimate\roop_ultimate_2027_master_upgrade_playbook_v5.md`, SHA-256 `95855a9bd72ba5db29725564ba3eca4046f49ef2aeeb668490c4908bb489cc2b`. The handoff copy matches.

## Workspace and preservation

- Product worktree: `G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027`, branch `feat/roop-ultimate-2027`, HEAD `0a1581153bab653d8c7257df8d6b3fd2736d8c83`.
- Latest status snapshot had 431 modified/untracked entries. Preserve all. Product changes belong in this worktree; the parent checkout is separate and dirty.
- No commit or push has been made.
- Local progress dashboard: `http://127.0.0.1:8765/`; source/status data are in `V5_AGENT_HANDOFF/progress-dashboard/`.

## Ledger truth

- The ledger has 33 receipt rows through P7B, but the latest observed validator run returned `valid=false`, 3 errors and 136 warnings. It computed `next_stage=P0A` while the stored value is `P7C`.
- The hard errors are unowned `docs/development/CONTRIBUTING.md`, unowned `update_manifest.json`, and the derived next-stage mismatch. P7C must claim its exact reviewed `update_manifest.json`; keep `CONTRIBUTING.md` deferred to P7D with exact base/worktree states. Recompute before binding because the P7C writer is changing the manifest.
- Product drift is currently warning-level in the default lenient validator. Do not run `--strict` as a stage gate and do not call the 33 receipt rows validator-confirmed. Current formally confirmed count is **0/42** while the ledger is invalid.

## P7C — active fix after independent FAIL review

- The P7C writer’s last focused run reported 159 passed, 1 skipped and 1 warning, plus manifest consistency, `node --check update.js`, and `git diff --check` passing. This result predates the new lifecycle fix and is not final stage evidence.
- Independent review found a real Pinokio lifecycle bug: `update.js` marks InstallState incomplete before `update_manager.py apply` has admission/authentication. Refusal can leave a previously ready installation fenced. The already-current path also creates no pending transaction, then fails at `post-mutation-start` and can leave startup fenced.
- The writer is fixing ordering and safe no-op behavior, with regression tests for refused and already-current updates. Do not bind P7C until the final focused tests, generated manifest, independent re-review and validator run pass.
- Detached Ed25519 signing binds the immutable candidate SHA and canonical manifest digest and checks an exact allowlisted HTTPS origin. Production trust-root/key/release-record provisioning is absent, so real update application remains fail-closed and **UNVERIFIED**. SBOM coverage is declared Python/npm inputs and rights-registry entries, not installed/native closure or verified model bytes.
- `app/roop/core.py` remains an unexplained concurrent/unowned modified path. Review found its duplicate benchmark dispatch is not reachable through normal `run.py` CLI benchmark flow, but keep it outside P7C until its owner is identified.

## P7D — gate runs found defects; remediation active

- Full non-GPU run exited 2 before tests ran with two collection errors: missing `AngleResilientSCRFD` and `DENSE_MAX_YAW_DEG`. A guardrails patch now adds `DENSE_MAX_YAW_DEG`, `estimate_yaw_5pt`, and the yaw fallback. Its pure checks passed 4/4, but the whole focused file still had 5 failures and 2 errors due missing optional `kornia`/`av` and unavailable/rights-blocked SCRFD. The detector implementation/export is being investigated; no placeholder pass is allowed.
- Required UI/backend integration run reported 91 passed, 3 skipped, 3 failed. All three are consent 403s in `tests/test_ui_v2_api_contract.py`; a separate lane is correcting the fixture through the supported authorization flow without weakening production consent.
- V2 `npm ci --offline` passed (67 packages). Log: `docs/audits/2027-v5/evidence/P7D-offline-npm-ci-20261221T084100Z.log`, SHA-256 `79e02bc8de263a7e7e97d5809794d736566a7f633ee0de0881b14b06732a3699`.
- Root `npm ci --offline` failed because cached `ws@8.21.3` is missing. Log: `docs/audits/2027-v5/evidence/P7D-root-offline-npm-ci-20261221T084300Z.log`, SHA-256 `360ec48f8891fa3c7dd17ceb27e36dcc08122c2a5d5ebf86aa7ffc4765cab25f`.
- V2 check log: `docs/audits/2027-v5/evidence/P7D-react-offline-checks-20261221T084500Z.log`, SHA-256 `58a56ffd2cdd0d2d8f9a2cf92d69bd78079691b9e23acb81bc43e522612b00dd`. Results: lint, generated type check, build, offline check and render checks exited 0; typecheck/ATier checks could not resolve root TypeScript; mock E2E could not start because root `tsx` is missing. These dependency-limited checks remain unverified, not passed.
- Full-suite failure log: `docs/audits/2027-v5/evidence/P7D-python-nongpu-20261221084601-parentvenv.log`, SHA-256 `d8638811cb58a7d5354032de97bfc23d696f4f83c403bba44b680de2fd21660a`.
- Integration failure log: `docs/audits/2027-v5/evidence/P7D-backend-ui-update-20261221084653.log`, SHA-256 `1f23e9e9e80b8a8d8f9a2cf92d69bd78079691b9e23acb81bc43e522612b00dd`.
- Guardrails focused log: `docs/audits/2027-v5/evidence/P7D-guardrails-focused-20261221T085022Z.log`, SHA-256 `0fc1c2e9239f9c66ae47a7646164099041a603c0462a1d6467a01158f6ddc034`.
- P7D has no acceptance receipt yet. Its readiness receipt is stale; regenerate only after current checks and ledger reconciliation.

## Agent roster (latest confirmed)

Three child agents are active under the user’s four-child maximum:

1. P7C updater writer — InstallState ordering/no-op lifecycle, tests and manifest.
2. Detector API investigation — correct `AngleResilientSCRFD` implementation/export, no placeholder.
3. P7D consent contract fix — scoped fixture updates using existing consent flow.

The orchestrator owns source integration, evidence, validator/ledger reconciliation and stage reviews. A completed guardrails lane added the missing yaw API; four pure checks passed, but optional/model tests are still unverified.

## Remaining order

1. Finish P7C lifecycle fix, exact manifest check, focused tests and independent review; reconcile its path ownership and bind only with accepted evidence.
2. Finish P7D missing API/consent test fixes; run the required Python and React checks again. Complete available local checks and record missing root dependencies, optional packages, model rights, browsers, GPU and clean-host items as `UNVERIFIED` only where the lenient playbook allows.
3. Create current P7D checks/readiness/support-matrix/review evidence and bind P7D.
4. Continue P8A–P8G in order. Existing inventory says the byte budget, interval algebra, governor hysteresis and segment ledger helpers are mostly test-only; integrate with the live provider/scheduler/cache/governor/writer paths. P8E requires AGENTS’ 600-frame counterbalanced benchmark/null control with live configuration, 20 threads, faces/s and swap rate.
5. Refresh release verification from the validated ledger and run final available release checks. Do not claim untested GPU, clean-install, live media or real publisher trust.

## Open risks

- P7C failed independent review and is being repaired; P7D has collection and consent-test failures. No stage beyond P7B is formally accepted, and the whole ledger is invalid.
- Root npm dependency cache is incomplete. Offline UI checks passed only where their required packages were installed; typecheck/ATier and mock E2E did not run successfully.
- Real publisher trust, 4070/3060 qualification, live-media and clean-host update/install evidence remain unverified.
- Do not delete old logs, reset dirty files, commit or push while the worktree and ownership are being reconciled.
