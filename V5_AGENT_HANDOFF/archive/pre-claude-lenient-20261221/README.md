# ROOP Ultimate V5 — agent handoff

Updated 2026-12-20T22:10:41Z. This folder is the paused Claude Code continuation record and includes the owner-amended gate policy plus a portable progress dashboard bundle.

Read `AGENT_START.md`, then the first (live) section of `CURRENT_CHECKPOINT.md`. Read both full playbook copies: the root original and the owner-amended handoff copy. The amended copy governs this continuation's gate interpretation; it does not yet change the executable validator/manifest. Do not treat older checkpoint history, old test logs, or the stale validator snapshot as current evidence.

| Document | Purpose |
|---|---|
| `CURRENT_CHECKPOINT.md` | Live stage, exact next actions, evidence gaps and preserved history |
| `CLAUDE_CODE_PROMPT.md` | Paste-ready continuation prompt with pinned hashes and exact resume state |
| `VALIDATION_GATE.md` | Ledger gate rules |
| `BLOCKERS.md` | Prior blockers; recheck against current checkpoint |
| `TESTING.md` | Test commands and historical suite results |
| `STAGE_MATRIX.md` | All 42 manifest stages |
| `CODE_CHANGES.md` | Existing change inventory |
| `STAGE_ACTIVITY.md` | Receipt-backed stage-by-stage code/config and changed-test-file counts |
| `SNAPSHOT.json` | Machine-readable current snapshot |
| `LEDGER_VALIDATION_CURRENT.json` | Current validator state, explicitly stale until rerun |
| `WORK_LOG.md` | Append-only change log |
| `progress-dashboard/` | Complete portable dashboard source, visual assets, Python server, and status snapshot |

## Use the dashboard from any coding client

Copy or open this handoff folder, then follow `progress-dashboard/README.md`. The server is stopped at pause. From a terminal in `progress-dashboard/`, run `python server.py --port 8765` and open `http://127.0.0.1:8765/`. Python 3 standard library is the only runtime requirement. The dashboard can sit beside Codex, Claude Code, or Antigravity; it does not embed into or query those clients. Its page refreshes the local `status.json`, so the current agent must update that file from verified evidence and the live roster after each material checkpoint.
