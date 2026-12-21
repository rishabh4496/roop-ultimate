# Handoff update protocol

The orchestrator is the sole writer of this folder. Refresh it after each stable stage checkpoint, whole-prefix validator run, or material agent-roster change.

1. Keep CURRENT_CHECKPOINT.md as the canonical live narrative. Keep README.md, STATUS.md, CONTINUATION.md and BLOCKERS.md concise and consistent with it.
2. Update WORK_LOG.md with UTC time, changed handoff paths, exact commands, exit codes and observed pass/fail/skip counts. Label agent-reported results and setup failures accurately.
3. Update EVIDENCE_INDEX.md with exact paths and recomputed SHA-256 values. Distinguish current from historical evidence and report mocked/synthetic limits.
4. Regenerate STAGE_MATRIX.md from the current manifest. A stage is accepted only when a current validator run proves it.
5. LEDGER_VALIDATION_CURRENT.json must distinguish stored ledger pointer, last validator-computed next stage, accepted prefix, and whether the snapshot is stale. Never infer a missing field.
6. SNAPSHOT.json and progress-dashboard/status.json must use the actual manifest and live agent count. A snapshot is not a live service or proof.
7. Preserve historical failures and prior checkpoints; append corrections rather than deleting history. Do not delete or clean user/worktree files.
8. The user authorized more than ten active child agents. Query the actual host cap in each session; Codex exposed 20 child slots in the prior session. Do not try to remove or bypass a platform cap. Use more than ten only if the host supports it and the work benefits. Keep assignments non-recursive, bounded and non-overlapping; do not create idle workers. Count only tool-confirmed active agents.
9. Keep the formal stage evidence under the active feature worktree; this folder is navigation/handoff. Do not mutate stage receipts or ledger while updating these navigation snapshots unless the stage work specifically requires it.
10. Record the current UTC time and exact status-entry count. After writing JSON, parse it and verify the active manifest contains 42 unique stage IDs.
