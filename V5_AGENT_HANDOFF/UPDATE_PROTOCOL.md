# Handoff update protocol

1. One agent at a time writes this folder; sub-agents never do.
2. After each accepted stage or material change: run tools/make_stage_matrix.py from the worktree root
   (rewrites STAGE_MATRIX.md, SNAPSHOT.json, LEDGER_VALIDATION_CURRENT.json), then update
   CURRENT_CHECKPOINT.md, BLOCKERS.md, TESTING.md, CODE_CHANGES.md as needed.
3. Append to WORK_LOG.md: UTC time, changed paths, exact commands, exit codes, pass/fail/skip counts.
4. Never delete history; move old versions to archive/.
5. A stage is accepted only when the ledger has it and the validator run is valid.
6. At most two sub-agents at a time (owner limit), with separate files.
