# ROOP Ultimate V5 agent handoff

Updated UTC: 2026-12-20 17:02 UTC.

This folder is the navigation handoff for another agent. Start with CURRENT_CHECKPOINT.md, then read CLAUDE_CODE_PROMPT.md. The prompt directs Claude Code to the existing worktree and the exact first verification task.

## Current verified position

- Worktree: G:\pinokio\api\roop-ultimate\.worktrees\feat-roop-ultimate-2027
- Branch / HEAD: feat/roop-ultimate-2027 / 0a1581153bab653d8c7257df8d6b3fd2736d8c83
- 454 status entries including expanded untracked files were observed at 17:02 UTC. Preserve all of them.
- The manifest has 42 stages. No current accepted prefix is established.
- Stored ledger pointer is P1B. The last saved whole-prefix validator output is stale: invalid, 24 issues, computed P0C, with no accepted_stages field. Re-run the current validator before choosing a stage.
- The ledger-focused regression suite passed 87 tests with 1 skipped, exit 0. This is not full-prefix validation.
- The exact P1B required suite could not collect in the available Python 3.10 environment because torch, onnx and insightface are missing. No test bodies ran.
- Before pause, 11 child agents were active; they were stopped. Current active child count is 0.

## Start here

1. Read the repository AGENTS.md and the complete playbook copy in this folder. The playbook SHA-256 is 23165f0ab9097af940deb91480c07b7af718354e16194d8f693cc51d6e2d654c; the V5 instructions are lines 1-2497, with historical V4 starting at line 2498.
2. Read CURRENT_CHECKPOINT.md and the current evidence/ledger docs.
3. Confirm the existing feature worktree and preserve its dirty state.
4. Review the validator and test hashes, then run a fresh whole-prefix validation. Resume at the stage the current output proves.

## Navigation

- CURRENT_CHECKPOINT.md: canonical live handoff state and immediate next steps.
- CLAUDE_CODE_PROMPT.md: copy-ready prompt for Claude Code.
- STATUS.md, CONTINUATION.md, BLOCKERS.md, EVIDENCE_INDEX.md and STAGE_MATRIX.md: concise current views.
- LEDGER_VALIDATION_CURRENT.json and SNAPSHOT.json: structured status snapshots.
- WORK_LOG.md: chronological record; append corrections, never delete history.
- UPDATE_PROTOCOL.md: rules for refreshing this folder.
- ORIENTATION_RESTORE_RESUME.md: historical P2A geometry context; not the current resume stage.
- progress-dashboard/status.json: snapshot only. The local dashboard server/browser is not currently verified.
- Archived prompts/checkpoints and the copied playbook are retained as history/reference and were not rewritten.
