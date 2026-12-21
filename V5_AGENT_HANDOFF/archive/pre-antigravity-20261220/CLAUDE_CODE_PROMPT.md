# Claude Code continuation prompt

You are continuing the existing ROOP Ultimate 2027 V5 upgrade. Resume in the existing feature worktree; preserve its current dirty state. Do not restart the project or trust old summaries over current files.

## Required reading before edits

1. Read G:\pinokio\api\roop-ultimate\AGENTS.md in full.
2. Read V5_AGENT_HANDOFF\roop_ultimate_2027_master_upgrade_playbook_v5.md from the first byte to the last. Verify SHA-256 23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c. It has 6007 lines; V5 is lines 1-2497 and historical V4 begins at line 2498. Follow V5 and current AGENTS.md.
3. Read CURRENT_CHECKPOINT.md, STATUS.md, CONTINUATION.md, BLOCKERS.md, EVIDENCE_INDEX.md, LEDGER_VALIDATION_CURRENT.json, SNAPSHOT.json, STAGE_MATRIX.md and UPDATE_PROTOCOL.md in V5_AGENT_HANDOFF.
4. In the worktree, read docs/audits/2027-v5/evidence/v5-stage-manifest.json, stage-ledger.json, P0C.json, P0C.md, P1B.json, P1B.md, docs/audits/2027-v5/RESUME.md, the validator source/tests and the exact evidence logs listed in EVIDENCE_INDEX.md. The worktree RESUME.md is known to be stale; compare it against CURRENT_CHECKPOINT.md and the current validator output.

## Worktree and preservation

Work only in G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027 on branch feat/roop-ultimate-2027 at HEAD 0a1581153bab653d8c7257df8d6b3fd2736d8c83. At 2026-12-20 17:02 UTC, git status --short --untracked-files=all showed 454 entries. Recheck before work and preserve every tracked and untracked path. Do not reset, clean, stash, delete user files, or overwrite another agent's changes.

## Exact starting point

Do not assume P1B is the current stage. The stored ledger pointer says P1B, but the last saved whole-prefix validator output is from 16:12 UTC, invalid with 24 issues, and computed P0C. That output has no accepted_stages field or process exit code and is stale. The current validator SHA is 6e2dfad5e0b83666840ef087ad1218e04f10c4c44e5697b5285796518216560a; its test SHA is 4cb47696067cfaa2b3c1181726285ef45cfe5eb95df00a8d1cc2372345e3454a. The focused ledger suite passed 87, skipped 1, exit 0, but this is not whole-prefix validation. Your first execution task is to review the current validator/tests and run a fresh whole-prefix validator against the current tree. Capture the full command, cwd, UTC times, exit code, output and log SHA. Record the validator's actual accepted prefix and next stage exactly; do not infer them from the stored pointer.

The P1B required suite was attempted with the preinstalled Python 3.10 / pytest 9.1.1 and stopped at collection with exit 2 because torch, onnx and insightface were missing; test bodies did not run. The parent app/env interpreter did not have pytest. No packages were installed. Earlier 121-pass logs are from earlier source bytes and are not current acceptance evidence.

## Execution rules

Follow the 42-stage manifest in order. Fix the current validator's real errors first, and update receipts/evidence only with exact hash-bound artifacts and review that covers the current source. Do not force next_stage, soften gates, manufacture a PASS, or treat PASS_WITH_LIMITS as validator acceptance. Keep each stage's failure evidence and limits. Continue coding after the first current stage is proven; do not stop at reading/audit work.

Preserve the existing changes in app/roop/backend_manager.py (P1C TensorRT gate) and the detector-failure API test while checking ownership and tests. The P1C tests were not run. The API regression test was not run and its production fix was not verified. Do not treat either as completed.

The user authorized more than ten concurrent child agents. Codex previously exposed 20 child slots, and 11 children were active before pause; zero are active now. Query Claude Code's live agent limit and roster. If the host supports more than ten, use a bounded swarm with distinct roles and file ownership. Do not claim unlimited capacity or attempt to bypass a platform cap. Do not spawn recursively or create idle agents.

Check the live AGENTS.md and companion policies before relevant edits. Respect model rights, consent/privacy, and the two hardware profiles. Do not claim real-media, GPU, performance, licensing or release qualification from synthetic tests. Do not commit or push until required suites, independent reviews and the ledger gate pass; follow the repository contribution rules.

After each stable checkpoint, update V5_AGENT_HANDOFF current files and the dashboard snapshot. The current dashboard server/browser was not verified. Finish with changed paths, exact tests and outcomes, remaining blockers, accepted stage count only if the current validator prints it, active agent count from the live tool, and risks.
