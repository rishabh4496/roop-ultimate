# Current V5 status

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

## Formal state

The active manifest contains 42 stages. There is no current whole-prefix validator run against the current validator/test bytes, so the accepted prefix and current next stage are not established.

The stored stage-ledger pointer is P1B. The last saved whole-prefix run (16:12 UTC) was invalid with 24 issues and computed P0C. That run predates later validator/test changes and has no accepted_stages field. Do not use the stored pointer or stale output alone to claim a stage is accepted.

## Worktree

- G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027
- Branch feat/roop-ultimate-2027; HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83
- 454 entries from git status --short --untracked-files=all observed at 17:02 UTC. Preserve all changes and untracked files.

## Latest tests

- P0C stage-ledger test file: 87 passed, 1 skipped, exit 0. Log docs/audits/2027-v5/evidence/logs/P0C-stage-ledger-focused-20261220T163653Z.log, SHA-256 65b2475a7642e1e27dc94fa5ea5c027d112f84eb9f50a32e68f32ad20ad3d5f4. This does not establish whole-prefix validity; the ignored pyreadline3 teardown error appeared after pytest's passing result.
- P1B required suite: Python 3.10 collection failed before test bodies because torch, onnx and insightface are missing. Exit 2. See EVIDENCE_INDEX.md.
- Supplemental FaceAnalysis and recognition checks passed with mocked/synthetic inputs only. They are not production model smoke evidence.

## Other in-flight changes

- P1C backend_manager.py now gates TensorRT on a detected CUDA device with at least 7 GiB; tests were not run.
- A detector-failure API regression test exists but is unrun; the associated production path was not reported as fixed or verified before pause.
- No current stage acceptance or handoff-level completion claim is made.

## Swarm and dashboard

The user authorized more than ten child agents. Codex exposed at most 20 child slots. Eleven were active immediately before pause; all active children were interrupted and the live roster was zero. Claude must query its own actual cap and report only confirmed counts. Dashboard status is a snapshot, and local service/browser availability is unverified.
