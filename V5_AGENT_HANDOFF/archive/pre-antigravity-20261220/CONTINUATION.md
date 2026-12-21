# Exact continuation point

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

The next step is whole-prefix validation against current bytes. Do not start a pillar implementation stage until the current validator output establishes the first unaccepted stage.

1. Read root AGENTS.md and the entire V5 playbook; confirm the playbook hash.
2. Verify the worktree path, branch, HEAD and current dirty state. Preserve all 454 observed status entries.
3. Inspect the current stage-ledger validator and its tests (hashes in CURRENT_CHECKPOINT.md), the P0C/P1B receipts, evidence bindings, stage manifest and stored stage-ledger pointer.
4. Run the validator from the existing worktree with a suitable already-installed Python interpreter. Capture the complete command, cwd, UTC start/end, process exit code, stdout/stderr and SHA-256 of the saved log.
5. Use the current validator's result to fix actual evidence/hash/ownership errors. Do not manually force next_stage, infer accepted stages, weaken checks, or rebind review evidence without confirming review scope.
6. Once the current prefix validates, proceed in exact manifest order through all remaining stages. For each stage, implement and test its contract, collect evidence, obtain separate review, validate, then refresh this handoff.

The 87-pass focused ledger suite is a current regression result, not a substitute for step 4. The 16:12 whole-prefix output is stale. P1B required-suite collection failed due missing dependencies in the available interpreter; investigate existing environments before any package change.
