# P0D — Reproducible environment, integration contracts, test lanes and release discipline

**Current state: PASS_WITH_LIMITS; P0D is accepted for sequential progression.** The independent review is hash-bound and the integrated whole-prefix validator passed with no errors and `next_stage=P1A`. P0A–P0D are now accepted. P0D’s five mandatory commands have current passing evidence, including the settings generator through the existing Python 3.10 app environment.

**Playbook SHA-256:** `23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c`  
**Dependencies:** P0A, P0B, P0C.  
**Scope:** environment inventory, lock/CI contracts, integration boundaries, test lanes, and update/rollback documentation. No app runtime, model, user media, owner configuration, installation, or hardware qualification was accessed.

## Environment and integration record

The host probe recorded Windows `10.0.26300.10253`, Intel Core i9-14900K, about 34 GB RAM, an RTX 4070 with 12,282 MiB, Node `v26.13.0`, npm `11.20.0`, Python `3.10.0`, and FFmpeg `2026-05-13-git-a327bc0561-full_build-www.gyan.dev`. This is inventory only; the active provider and both-device qualification remain unknown. The Windows Python launcher currently exposes Python 3.15, while the existing parent-install `app/env` supplies Python 3.10.20 and PyYAML 6.0.5. The worktree has no isolated app environment or Node dependency tree.

CI declares Node 22 and Python 3.10. It covers React UI 1, root TypeScript, generated settings, update-manifest checks, route/key parity, FFmpeg-backed tests, and the light Python profile on Ubuntu and Windows. It does not run the React UI 2 build/test lane.

Pinokio’s default menu starts `start_react.js`; `start.js` re-exports it. The launcher builds both React clients. The API serves V2 at `/` when `react-ui-v2/dist/index.html` exists, exposes V2 at `/v2/`, and serves V1 at `/v1/` with V1 as the root fallback when V2 is absent. The separate legacy menu action is `start_legacy.js`.

The current Pinokio `update.js` runs `python update_manager.py sync`, then Python/runtime and React dependency installation and builds both React clients. It does not call the manifest-gated `update_manager.py apply`; its compatibility, health, staging, and rollback contract is not a guarantee of the Update button. `docs/development/UPDATE_CONTRACT.md`, `docs/development/ENVIRONMENT_CONTRACT.md`, and the `apply_channel_gated` docstring were corrected to state this.

## Manifest checks

| Check ID | Current candidate status | Canonical evidence |
|---|---|---|
| P0D.API-SCHEMA | PASS | docs/audits/2027-v5/evidence/checks/P0D.API-SCHEMA.json |
| P0D.API-MOCK-PARITY | PASS | docs/audits/2027-v5/evidence/checks/P0D.API-MOCK-PARITY.json |
| P0D.SETTINGS-GENERATOR | PASS | docs/audits/2027-v5/evidence/checks/P0D.SETTINGS-GENERATOR.json |
| P0D.LIFECYCLE-CAPABILITY | PASS | docs/audits/2027-v5/evidence/checks/P0D.LIFECYCLE-CAPABILITY.json |
| P0D.API-ACCESS | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P0D.API-ACCESS.json |
| P0D.LEGACY-IMPORT | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P0D.LEGACY-IMPORT.json |
| P0D.UI-BUILD | UNVERIFIED | docs/audits/2027-v5/evidence/checks/P0D.UI-BUILD.json |
| P0D.INDEPENDENT-REVIEW | PASS_WITH_LIMITS | docs/audits/2027-v5/evidence/checks/P0D.INDEPENDENT-REVIEW.json |

## Command evidence

| Manifest command | Result |
|---|---|
| `P0D.capability-tests` | PASS: 17 passed. |
| `P0D.safe-path-tests` | PASS: 12 passed, 1 skipped, 11 deselected, 44 subtests passed. |
| `P0D.api-schema-tests` | PASS: 9 passed; one NumPy deprecation warning. |
| `P0D.api-mock-parity` | PASS: exit 0; 199 backend routes, 164 mock routes, 59/19 frame keys. This is allowlisted route/key drift evidence, not complete behavioral parity. |
| `P0D.settings-generated` | PASS: generated settings files are up to date using existing Python 3.10.20 `app/env`; no packages were installed. |
| `P0D.api-access-tests` | UNVERIFIED: collection stopped because `uvicorn` is unavailable; this is not an endpoint-test pass or source regression finding. |
| `P0D.legacy-import-tests` | UNVERIFIED: 3 failures and 3 errors stop at missing `torch`; this does not establish a source regression. |
| `P0D.root-typecheck` | UNVERIFIED: `tsc` is unavailable because Node dependencies are absent. |
| `P0D.v2-lint` | NOT_RUN: `react-ui-v2/node_modules` is absent. |
| `P0D.v2-build` | NOT_RUN: `react-ui-v2/node_modules` is absent. |
| `P0D.v2-offline` | NOT_RUN: `react-ui-v2/node_modules` is absent. |
| `P0D.clean-install` | NOT_RUN: P1A rights admission precedes package acquisition; no packages were fetched or installed. |

## Limits and gate state

P0D’s L1 checks have passing command evidence. The safe-path and API-schema pytest runs also emitted an ignored pyreadline3 teardown OSError after their successful summaries; both recorded process exit codes are zero. L2 remains `UNVERIFIED` because the isolated app dependencies needed to collect API and legacy import tests are unavailable. API access, legacy import, and UI build are manifest-permitted carry-forwards assigned to the P0D integration/environment owner for P1B. This records missing environment evidence; it does not turn those checks into passes. No real app/API startup, model inference, media quality, provider behavior, RTX 3060 qualification, or release claim is made.

The pytest summaries include unmodeled collection-error counts: `P0D.api-access-tests errors=1` and `P0D.legacy-import-tests errors=3`. They are documented as environment failures caused by missing `uvicorn` and `torch`, respectively.

The earlier blocked P0D review remains preserved as historical evidence. The current independent reviewer recommends PASS_WITH_LIMITS for sequential progression, and the final integrated prefix validator returned `valid: true`, `errors: []`, and `next_stage: P1A`. The validator log is hash-bound below. This is not a release approval.


## Final integrated prefix validation

Command: `py -3.15 scripts/verification/validate_v5_stage_ledger.py docs/audits/2027-v5/stage-ledger.json --root .` (repo root; exit 0). Result: `valid: true`, `errors: []`, `next_stage: P1A`.

Evidence log: `docs/audits/2027-v5/evidence/P0D-prefix-validation-current-20261220T021139Z.log` — SHA-256 `17f4f9157878a3d34aa166b11c58144d66bc45c87cf1daf1450ea5ccfb1fd3dc`.
