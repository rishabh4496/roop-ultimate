# ROOP Ultimate V5 evidence dashboard

This portable dashboard bundle displays a manual, evidence-backed snapshot of the V5 upgrade. It uses local HTML, CSS, JavaScript, JSON, and Python's standard library. It does not connect to Codex, Claude Code, Antigravity, or any agent runtime, and it does not control those processes.

## Open the dashboard

From this folder, start the loopback-only server when you choose to do so:

```text
python server.py --port 8765
```

On Windows, `py -3 server.py --port 8765` also works. Open `http://127.0.0.1:8765/`. If that port is already in use, select another available port such as `8766`. The server only serves dashboard files in this folder and binds to `127.0.0.1`.

The dashboard refreshes the local `status.json` file every five seconds. This only reloads the file; it does not make the information live. Do not stop or replace a server that another person or process started.

## What the status means

- **Bound** means a receipt is associated with a ledger stage. It does not mean the stage passed.
- **Fully verified** is counted only from the ledger's explicit `fully_verified_stages` value, which must be backed by current unqualified `PASS` evidence and satisfied required gates. `PASS_WITH_LIMITS`, `PASS_CORE_WITH_OPTIONAL_BLOCKERS`, `PWL`, and `NOT_RUN` never count as complete.
- The progress meter is labeled **stages 100% fully verified**. Its verified count and the bound-receipt count are separate values; for example, `0/42` verified can coexist with `42/42` bound.
- **Validator `next_stage: null`** is shown as the validator's output only. It is not interpreted as “all stages complete.”
- **Agent activity** is a timestamped manual snapshot captured from the agent tool. There is no live agent-status feed. The child-agent capacity is eight. Only directly observed active child agents are drawn; completed agents are omitted, and unused capacity is labeled unassigned rather than shown as idle workers. The page stops displaying worker activity 90 seconds after capture and shows `NOT OBSERVABLE` until the snapshot is refreshed.
- **Test evidence** distinguishes completed results from an in-progress run and preserves nonzero suite failures. A focused pass does not erase a failed full-suite run.
- **Lineage** compares the current root playbook hash with the playbook hashes pinned by the ledger and manifest. A mismatch is displayed as a warning.

The page uses text and color together for status, provides semantic headings and progress meters, supports keyboard focus and a skip link, and honors `prefers-reduced-motion`. No external fonts, scripts, images, or network APIs are used.

## Refresh the snapshot safely

After running the ledger validator and inspecting the current manifest/receipts, record verified data in `status.json`. Before refreshing:

1. Capture the current branch, HEAD, and dirty path count from the intended worktree.
2. Record the validator result and the receipt status distribution from actual output. Preserve warning and blocker counts.
3. Set `fully_verified_stages` only from current evidence that satisfies the governing playbook and required gate. Do not infer it from receipt binding, code presence, a targeted unit test alone, or `next_stage: null`.
4. Record only tool-confirmed active children with their capture time and observed assignments. Keep the eight-child limit explicit. Do not invent idle or completed workers; show any unused capacity as unassigned. If no trustworthy tool snapshot is available, remove the roster or leave it expired so the UI reports `NOT OBSERVABLE`.
5. Keep a failed full-suite result visible until a later full run passes. Record a focused pass separately and include the exact command and artifact path.
6. Update `updated_utc` only when the evidence snapshot itself is refreshed. Do not change product code, receipt files, or the stage ledger to make the dashboard look green.

All paths in `status.json` are relative to the repository root so the bundle remains portable with `V5_AGENT_HANDOFF`. File hashes identify the captured artifacts; the dashboard does not validate those hashes on its own.

## Bundle files

- `index.html` — accessible dashboard structure and illustrated office view.
- `dashboard.css` — responsive dark operations-room styling and 2D scene.
- `dashboard.js` — safe text rendering, evidence progress, and manual-snapshot expiry.
- `status.json` — the latest manually recorded evidence snapshot.
- `server.py` — loopback-only static file server using the Python standard library.
