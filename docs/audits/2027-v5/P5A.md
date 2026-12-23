# P5A - Commands, state and previews

**Disposition:** `PASS_WITH_LIMITS`. The hash-bound receipt (`P5A.json`, 2026-12-20) and the ledger are unchanged; this file records the
follow-up of 2026-12-22 (branch `v5-p5a-state`, on top of `v5-p4c-quality-lock`) and is not a new receipt.

| Defect | Before | After | Test |
|---|---|---|---|
| The engine restarts while a tab is open | the tab ignored every status until it was reloaded | it follows the new process, and still drops late answers from the old one | `render-transactions.mjs`, `e2e/run.spec.js` |
| An answer about clip A arrives after the user opened clip B | A's people were shown on B, in 9 actions | dropped, with a note | `render-state-races.mjs` |
| Clips are switched quickly | a slow earlier switch could win | the last one chosen wins | `render-state-races.mjs` |
| The answer to Start or Add to queue is lost, and it is pressed again | could run twice | the engine recognises the repeat and runs it once | `test_command_ledger.py`, `render-state-races.mjs` |
| Start is pressed while a setting is unsaved or refused | rendered with the engine's old value | saved first; if refused, nothing starts and the setting is named | `render-state-races.mjs` |
| The sources or settings change while a preview is drawn | the old picture was shown as current | dropped and asked again | `render-state-races.mjs` |
| Saved per-clip tools in the browser are damaged | wrong types reached the screens | damaged parts are dropped | `render-state-races.mjs` |

The new checks were run before the fixes and failed.

## Contract

- **Command id.** `POST /api/swap`, `/api/queue/add` and `/api/queue/add_batch` accept `command_id`. Same id and content: not run again, answered with
  `replayed: true`. Same id, other content: 409 `command_conflict`. Still running: 409 `command_pending`. Without an id nothing changes. The UI
  (`react-ui/src/sendOnce.js`) repeats a command only when its answer never came or was a server error.
- **What is stored.** `app/command_ledger.json` (git-ignored, last 200): the id, a SHA-256 of the request, the time, the status and project id.
  No media path, name or face data.
- **Snapshot number.** `/api/progress` and `/ws/telemetry` share one `snapshot_seq`; `snapshot_epoch` names the engine process.
- **Preview key.** Clip, frame, selection version, generation and the content of the request. All must match for a picture to be shown.
- **Before Start.** Pending settings and person-mapping writes are sent and answered first. The mapping also travels in the request, and the
  engine refuses an old selection version.

## Not built

- Stop and Pause are not tied to one render: a wrong refusal of Stop is worse than the rare late click.
- Changing or removing a queued job has no revision check; other changing routes have no project revision.
- "Verified complete" needs the output verifier (P8). Until then a finished render makes no such claim.
- The 1.0 screen's own Start sends no command id. Its queue does.
- Opening another clip while a batch is being prepared can leave one clip out of the batch (it is listed as skipped), and the first clip is opened again at the end.

## Gate

| Check | Result |
|---|---|
| Full non-GPU backend suite | 9,974 passed, 116 skipped, 0 failed |
| UI state checks (`npm run test:render-checks`), lint, build | passed |
| Browser tests with the demo engine (`run`, `studio`, `studio-audit`, `readiness`) | 35 passed; `run` (9) again after the last fix |
| Quality lock (`make_quality_lock.py --check`) | matches, no locked file changed |

One independent read-only review (Haiku) of the code. Of its six points, one was a real gap and is fixed: a late answer that crossed two restarts could
freeze the status. Two are listed above as limits, and three were checked and are not defects.

## UNVERIFIED / NOT RUN

- Two real browser tabs against the real engine, a real Start or preview through the web interface, a full disk, and a restart during a render.
- Type check of the UI: TypeScript is not installed here.
