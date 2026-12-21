# Current blockers and limits

## Update 2026-12-20 17:42 UTC (Claude Code, lenient gate)

- Validator: exit 0, valid=true, next_stage=P1C, errors 0, warnings 75. Accepted prefix: P0A, P0B, P0C, P0D, P1A, P1B (6/42). Log logs/whole-prefix-validation-20261220T174213Z.log SHA-256 e0b2a7e872560c39084a7ec3a2694674cb2152b1df8fb836077919f637dae727.
- Branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83, dirty entries 496. Validator SHA-256 c716f2042e46f176f3c557c1c4b6f371d152c1772648b4a5883f0dca9dde5121; ledger test SHA-256 faeb3801186d5d2627a9bc963d1bf0dcce77a507bd7d7f9ec14b532a3438506b; ledger SHA-256 f53529a884bf1df729d300e95c94013b44721823d5a5e5967431f55667bb1bf1.
- Owner decision still in force: "Keep it lenient". Sub-agent limit: two (Haiku).
- P1B requalified and accepted: an independent review first returned FAIL (quarantine race, cleanup flake); both fixed, re-review PASS_WITH_LIMITS. Tool: tools/rebind_p1b.py.
- After P1B: admission now precedes quarantine in repair_artifact (one carried item); pose_embedding_for_target added (stage0 table was unbuildable); head fade restored in expression_fidelity (was a NameError at the base commit); detector failures now reach the job log and result; queue snapshot tolerates an unset output path.
- Required tests pass for P1D (102), P1E (15), P1F (85), P2A (86), P2B (162); P1G (27). These stages still need receipts and reviews.
- P1C BLOCKED on the owner: its required commands run `npm ci` in react-ui-v2 (no node_modules here) and `portable/run.bat --setup-only --offline`, which install packages; `pip check` fails because the shared venv has omegaconf 2.4.0 and hydra-core needs <2.4. Installing or changing the venv was not authorized.
- Disclosure: running the base commit's tests from a scratchpad export downloaded about 360 MB of models into that scratchpad folder (scratchpad/baseline_head/app/models). Unused; not deleted.
- Not verified: real media, GPU render, RTX 3060, a real Pinokio install.

Everything below this line predates the update above.

## Update 2026-12-20 17:24 UTC (Claude Code, lenient gate)

- Validator: exit 0, valid=true, next_stage=P1B, errors 0, warnings 161. Accepted prefix: P0A, P0B, P0C, P0D, P1A (5/42). Log logs/whole-prefix-validation-20261220T172407Z.log SHA-256 7a0b867e01150bd556403644da418b5e7287f5c6d604340672562203dc74b48c.
- Branch feat/roop-ultimate-2027, HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83, dirty entries 486. Validator SHA-256 c716f2042e46f176f3c557c1c4b6f371d152c1772648b4a5883f0dca9dde5121; ledger test SHA-256 faeb3801186d5d2627a9bc963d1bf0dcce77a507bd7d7f9ec14b532a3438506b; ledger SHA-256 8a8b064a165b5b1598ebaae58ae14e1a2a8b84925317bff39e3fd3834fe436a9.
- Owner decision: "Keep it lenient" (changed product source and unlisted files warn; `--strict` blocks; data, logs, reports and reviews stay hash-exact). Owner also limited sub-agents to two and asked to keep going.
- P0C requalified with an independent review (PASS_WITH_LIMITS): docs/audits/2027-v5/evidence/reviews/P0C-independent-review-lenient-gate-20261220.json. P0D and P1A receipts changed only in their dependency hashes.
- P1B was removed from the ledger prefix: its report asks for a new independent review. Required command passed 121, skipped 1, on reruns; one intermittent failure of test_corrupt_model_is_quarantined_when_replacement_fails was seen once and is being traced.
- App fixes: non-frontal router constructed and reset (off unless ROOP_NONFRONTAL_MASK=auto); far-cheek taper restored in mask_engine.anatomy (caller still passes yaw 0); preview HUD pose; 68-point autorotate condition. P1C: 6 GB TensorRT denial tests, strict npm ci with a ci-failed marker in install.js and update.js.
- Playbook copy restored at the repo root (the P0C reference command reads it there); original stays in V5_AGENT_HANDOFF.
- Receipts before requalification: V5_AGENT_HANDOFF/backups-pre-manifest-edit/pre-requalify. Tool: V5_AGENT_HANDOFF/tools/rebind_p0c_lenient.py.
- Not verified: real media, GPU render, RTX 3060, a real Pinokio install. Three old test files import modules absent from the base commit (angle_portfolio, stab_dedup, procmgr_stabilization).

Everything below this line predates the update above.

Updated UTC: 2026-12-20 17:02 UTC.

## 1. Whole-prefix validation is stale

The 16:12 UTC validator log is invalid with 24 issues and computed next_stage P0C, while the stored stage-ledger pointer says P1B. The output has no accepted_stages field and is stale after validator/test changes. Current validator SHA-256 is 6e2dfad5e0b83666840ef087ad1218e04f10c4c44e5697b5285796518216560a; current ledger-test SHA-256 is 4cb47696067cfaa2b3c1181726285ef45cfe5eb95df00a8d1cc2372345e3454a.

The latest focused ledger suite passed 87 tests and skipped 1, exit 0. It does not replace a fresh whole-prefix run or independent review. The validator reviewer was interrupted before delivering a final review artifact.

## 2. Required P1B suite could not collect

The exact required P1B command was attempted with Python 3.10 / pytest 9.1.1. It exited 2 during collection because torch, onnx and insightface were missing; the runtime also reported missing nvidia. Test bodies did not run. A second attempt with the existing app/env interpreter exited 1 before collection because pytest was absent. No packages were installed or updated. Historical 121-pass results predate later source/test changes and cannot establish current P1B status.

## 3. New evidence is supplemental and limited

FaceAnalysis admission tests passed only against synthetic/mocked data. Recognition admission tests likewise mocked admission/hash/ORT. There is no real model load or production inference smoke, and the artifacts are not registered in a fresh valid receipt.

## 4. P1C change is unverified

app/roop/backend_manager.py now checks detected device VRAM before TensorRT selection, denying TRT below 7 GiB and failing closed when hardware information is unavailable. Tests were not run. Existing assertions for 6 GB admission and fresh-install provider defaults need a policy-consistent review and update.

## 5. API detector-failure behavior is unverified

A test was added to assert that an analyzer admission failure reaches API progress/error state rather than a false Done state. The test was not run; the related production path was not reported as fixed or verified before pause. Inspect app/api.py and app/tests/test_detector_failure_visibility.py diffs and receipt ownership before continuing these changes.

## 6. Later stages and hardware remain open

No full app suite, final render regression, GPU run, held-out real-media qualification, physical hardware validation, or final release evidence is recorded. Downstream static audits found further gaps, but no downstream stage can be marked accepted from those audits.

Do not delete evidence, relax a gate to force a pass, or treat PASS_WITH_LIMITS as acceptance without the manifest validator.
