# Current ROOP Ultimate V5 checkpoint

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

## Resume action

The next action is a fresh whole-prefix ledger validation. The saved 16:12 UTC validator result is stale, and the stored ledger pointer does not match it. Do not start implementation at P1B or P2A until a current validator run identifies the first unaccepted stage.

## Authoritative paths

- Repository root: G:\pinokio\api\roop-ultimate
- Existing worktree: G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027
- Branch and HEAD: feat/roop-ultimate-2027 / 0a1581153bab653d8c7257df8d6b3fd2736d8c83
- V5 playbook: V5_AGENT_HANDOFF\roop_ultimate_2027_master_upgrade_playbook_v5.md
- Playbook SHA-256: 23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c
- Manifest: .worktrees\feat-roop-ultimate-2027\docs\audits\2027-v5\evidence\v5-stage-manifest.json
- Manifest SHA-256: ca7aa91b1e696c0179643c0e308f1c3baaa7ea9fa597431d82dd21096e679a39
- Manifest stages: 42
- Worktree status: 454 entries from git status --short --untracked-files=all, observed at 2026-12-20 16:41 UTC. This is a dirty, uncommitted worktree. Preserve every tracked and untracked path.

## Latest whole-prefix validation

The last saved full validator output is docs/audits/2027-v5/evidence/P0C-prefix-validation-requalification-20261220T1612Z.log, SHA-256 0c669ca8a2e9554710a51150800717fed1bc2086275f8219d58bf1341902fb09.

It reported valid=false and 24 issues. Its computed next_stage was P0C while the stored docs/audits/2027-v5/stage-ledger.json pointer was P1B. The saved output has no accepted_stages field and no process exit code. It is stale because the validator and its tests changed afterward. It is not evidence of the current accepted prefix.

Current validator source SHA-256: 6e2dfad5e0b83666840ef087ad1218e04f10c4c44e5697b5285796518216560a.
Current ledger test SHA-256: 4cb47696067cfaa2b3c1181726285ef45cfe5eb95df00a8d1cc2372345e3454a.
The stored ledger pointer still says P1B. Do not manually advance it.

## Current verification evidence

- P0C ledger-focused suite: pytest.exe tests/test_v5_stage_ledger.py -q; exit 0; 87 passed, 1 skipped in 12.92 seconds. Log: docs/audits/2027-v5/evidence/logs/P0C-stage-ledger-focused-20261220T163653Z.log, SHA-256 65b2475a7642e1e27dc94fa5ea5c027d112f84eb9f50a32e68f32ad20ad3d5f4. Pytest printed an ignored pyreadline3 teardown OSError after the passing summary. This focused suite does not replace the whole-prefix validator or independent review.
- P1B required suite using the existing Python 3.10 interpreter and pytest 9.1.1: collection exited 2 with three errors; test bodies did not run. Missing imports were torch, onnx, and insightface; startup also reported missing nvidia runtime. Log: docs/audits/2027-v5/evidence/logs/P1B_SAFE_ACQUISITION_PY310_20261220T163707Z.log, SHA-256 f062e8c575274b0a3152dcb37b7af36ac2d39c2f298495f96538e180f922c055.
- The parent app/env interpreter attempt stopped before collection because pytest was absent. Log: docs/audits/2027-v5/evidence/logs/P1B_SAFE_ACQUISITION_PARENTENV_20261220T163510Z.log, SHA-256 4ba550cdd02e2efad6589d284c07e6e1da413838fee253c1cfdba5db3afcc0ce.
- FaceAnalysis admission supplemental test: 4 passed with 1 warning; synthetic and mocked admission only. It does not load a real model. See EVIDENCE_INDEX.md for test/log/summary hashes.
- Recognition engine supplemental test: 2 passed; synthetic bytes and mocked admission/hash/ORT only. It does not prove real model loading. See EVIDENCE_INDEX.md.
- P1C backend_manager.py has a new verified-device TensorRT rule (at least 7 GiB); its tests were not run. Existing 6 GB policy assertions need reconciliation.
- A detector-failure API regression test was added, but it was not run. No verified production fix for the false-success path was reported before pause. Inspect the current diff and ownership before resuming these changes.

## Swarm status

The user authorized more than ten active child agents. The Codex session exposed a maximum of 20 child slots; 11 children were active before the user paused the work. All remaining active agents were interrupted at pause, and the live roster then showed zero active child agents. No platform setting was changed. Claude Code must query its own actual concurrency limit and report the live count; it must not claim unlimited capacity or try to bypass a host cap. Use non-recursive, bounded assignments with one writer per shared file.

## First work after resuming

1. Read AGENTS.md and the entire V5 playbook. Verify the playbook SHA and the 6007-line read record.
2. Confirm worktree path, branch, HEAD and all current dirty/untracked entries. Preserve them.
3. Inspect the current validator source, current ledger tests, P0C receipt/check artifacts, manifest, stored ledger and exact validator log. Resolve whether the latest 87-pass suite is against the current validator bytes.
4. Run the whole-prefix validator against the current tree, save full output and process exit code to a new timestamped log, then hash it. Record its computed next stage and any accepted prefix exactly as printed.
5. Fix only the current validator’s reported issues, in manifest order. Reconcile receipt evidence and path ownership; do not hash-refresh a receipt as a substitute for the required independent review.
6. Once P0C is valid, continue at the actual first unaccepted manifest stage. Do not skip stages or infer acceptance from PASS_WITH_LIMITS labels.
7. Update this handoff after every stable checkpoint. Keep all evidence limits, failures and skipped checks explicit.

## Unverified boundaries

No full app suite, final regression render, GPU hardware validation, held-out media qualification, or full-prefix validator run against the current validator bytes is recorded here. No stage is newly accepted by this handoff update. The local dashboard JSON is a snapshot; its server/browser availability is unverified. The formal worktree docs/audits/2027-v5/RESUME.md is stale and must be reconciled only after reading the validator result and stage artifacts.
