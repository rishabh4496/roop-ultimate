# P5 / P6 open items vs current code

Sources: `docs/audits/2027-v5/P5A–P5F.json`, `P6A–P6D.json`, `evidence/checks/P5F.UI_ORACLE.json`.
No `P5*.md` / `P6*.md` stage reports exist; the JSON receipts are the stage reports. The only check file under `evidence/checks/` for P5/P6 is `P5F.UI_ORACLE.json`.
Classes: (a) already fixed, (b) code fix needed, (c) needs owner data, hardware, models, or a browser/human run, (d) policy or scope decision.

| # | Stage | Open item (receipt) | Current code evidence | Class | Fix / owner action and test |
|---|---|---|---|---|---|
| A1 | P5A | typecheck NOT_RUN ("TypeScript not installed") | `node_modules/typescript/bin/tsc` exists at worktree root; `react-ui-v2/package.json:12` resolves `../node_modules/typescript` | (b) | Receipt is stale. Run `npm run typecheck` in `react-ui-v2` and fix reported errors. Gate, not a unit test. |
| A2 | P5A | playwright-e2e NOT_RUN | no browser run evidence | (c) | Owner approves Playwright browser install, then run `npm run e2e`. |
| A3 | P5A | `acceptSnapshot` has no consumer; engine sends no seq | Consumer: `react-ui-v2/src/engine/run.js:19,25-31` (`acceptPoll`). Backend emits seq: `app/api.py:7351` (`/api/progress`, `snapshot_seq`/`snapshot_epoch`). | (a) ALREADY FIXED | none |
| A4 | P5A | idempotency keys with fingerprint conflict, durable ledger, verifier receipt, server-validated command envelope not built | not present | (d) | Backend scope decision: build now or defer. |
| A5 | P5A | live multi-tab / reload NOT_RUN | none | (c) | Owner runs a live browser session. |
| B1 | P5B | skip-link e2e written, NOT_RUN | e2e spec exists, not executed | (c) | Run with A2's Playwright install. |
| B2 | P5B | responsive docking (Split.jsx), single layout API, 4.5:1 contrast, zoom audits not done | `react-ui-v2/src/ui/Split.jsx:124` has matchMedia, so docking is partial | (d) | Scope decision: which of these ship in v5. |
| B3 | P5B | manual assistive-technology audit NOT_RUN | none | (c) | Human audit with a screen reader. |
| C1 | P5C | 12 styles are token tiers, not layout adapters | `react-ui-v2/src/ui/workstations.js`, `StyleDeck.jsx` | (d) | Policy: keep tokens only, or build layout adapters. |
| C2 | P5C | only Georgia serif; fonts not bundled; style 01 keeps current look, not #0D0E11 | no font files in repo | (c) | Owner supplies licensed font files. Colour choice is (d). |
| C3 | P5C | 120-cell screenshot tour, human review, forced-colours, 200% zoom, touch NOT_RUN | none | (c) | Human/browser run. |
| C4 | P5C | `workstations.js` stepping has no unit test | only `StyleDeck.jsx` imports it; no test file | (b) | Call site exists. Add render check in `react-ui-v2/.render-check/` for step/persist. |
| D1 | P5D | `toBacking`, `fitRect`, `imageToScreen` have no production caller | `react-ui-v2/src/studio/preview/pixelMath.js:47,58,68`; only `react-ui-v2/.render-check/render-twostep.mjs` imports them. `Loupe.jsx:4` uses `screenToImage` only. | (b) | Intended call site: `Stage.jsx` fit box (`fitRect`) and `Loupe.jsx` backing size (`toBacking`). Or delete exports. Test: `render-twostep.mjs`. |
| D2 | P5D | kinetic instrumentation, diagnostic sweep, spring math, RAF manager, telemetry governor not built | none | (d) | Scope decision. |
| D3 | P5D | live GPU overhead, presented-frame p95 NOT_RUN | none | (c) | GPU and browser run on owner hardware. |
| D4 | P5D | bulk-delete two-step not exercised in browser | `react-ui-v2/src/screens/Outputs.jsx` uses `useTwoStep`; no browser run | (b) | Add e2e spec in `react-ui-v2/e2e/` for bulk delete arm/confirm. |
| D5 | P5D | per-card and Delete-key still use `window.confirm` | `react-ui-v2/src/screens/Outputs.jsx:114` | (d) | Policy: should per-item delete also use two-step. |
| E1 | P5E | Model Center read-only: no install/repair/cancel, no rights/disk reserve, no Reverify | `react-ui-v2/src/screens/ModelCenter.jsx`; calls `/api/models/integrity`, `/api/models/helpers`; no re-hash route | (d) | Scope decision: whether a Reverify route is added. |
| E2 | P5E | Render Observatory S1–S4 lanes, bottleneck, diagnostics export not built | none | (d) | Scope decision. |
| E3 | P5E | RecoveryDesk assumes `/api/projects` shape | `app/routes_projects.py:223-257` returns `{"projects":[checkpoints.summarize(...)]}`; `RecoveryDesk.jsx` reads `p.state` only | (b) | Compare every field used in `RecoveryDesk.jsx` with `checkpoints.summarize` output. Add fixture test in `react-ui-v2/e2e/`. |
| E4 | P5E | review desk and Outputs verification not built | none | (d) | Scope decision. |
| E5 | P5E | live-backend E2E NOT_RUN | none | (c) | Owner runs the live backend. |
| F1 | P5F | "Python oracle port not produced" | `scripts/verification/ui_v5_oracle.py`, `tests/test_ui_v5_oracle.py`, `docs/audits/2027-v5/evidence/checks/P5F.UI_ORACLE.json` (25/25 pass, status PASS_WITH_LIMITS) | (a) ALREADY FIXED | none |
| F2 | P5F | repo-gates JSON evidence, ui-matrix screenshots, live cold start, independent review seat not produced | none | (c) | Screenshots and cold start need browser and owner. Review seat needs a human. |
| F3 | P5F | npm ci, Playwright, typecheck NOT_RUN | see A1 (typecheck), A2 (Playwright) | (c) | Owner approves Playwright install. Typecheck is (b) per A1. |
| F4 | P5F | UI handoff published at `docs/audits/2027-v5/UI_HANDOFF.md` | file exists | (a) ALREADY FIXED | none |
| G1 | P6A | real-project roundtrip UNVERIFIED (plan_hash equality) | none | (c) | Owner supplies an authorized sample `.roop` project; run headless runner. |
| G2 | P6A | `render_plan.migrate_project` has no caller; wiring would reject project_version 0 | `app/roop/render_plan.py:116-122` rejects version < 1; `app/roop/project_io.py:241-262` `load_project` never calls it | (b) | Call site: `project_io.load_project` after `json.load`. Lift version 0 to current before `migrate_project`. Test: `app/tests/test_p6_render_plan.py`. |
| G3 | P6A | no path allowlist/relink, fast vs full digest split, journal bounding, autosave restore | none | (d) | Scope decision. |
| H1 | P6B | `queue_transitions.py` has no caller | only `app/routes_queue.py:187` comment; `app/roop/queue_transitions.py` imports `render_plan` only | (b) | Call sites: `app/routes_queue.py` state changes, `app/roop/distributed_render.py` `record_commit`. Map PREPARING/PROCESSING to RUNNING, INTERRUPTED/RECOVERABLE to RECOVERY_REQUIRED. Test: `app/tests/test_p6_queue_transitions.py`. |
| H2 | P6B | RUNNING is one state, not per-stage | none | (d) | Policy decision. |
| H3 | P6B | crash-injection, disk-full, power-loss UNVERIFIED | `app/tests/test_segment_concat_disk_full.py` covers disk-full only; no crash-injection test | (b) | Simulated crash test in `app/tests/test_checkpoint_segment_commit.py`. Real power pull is (c). |
| I1 | P6C | `review_events.py` has no API route or UI consumer | `app/roop/review_events.py:33,56,73` (`make_event`, `append_event`, `review_queue`); no caller | (b) | Call site: a route in `app/routes_queue.py` or `app/routes_projects.py` calling `append_event`. Test: `app/tests/test_p6_review_events.py`. |
| I2 | P6C | review desk UI and abstention/coverage metrics missing | none | (d) | Product scope decision. |
| I3 | P6C | privacy/retention for review events undefined | none | (d) | Policy decision. |
| J1 | P6D | real media export UNVERIFIED (no ffprobe/full decode) | none | (c) | Owner supplies an authorized export; install/run ffprobe. |
| J2 | P6D | `pts_rescale.py` not called by finalize_output or distributed_render | `app/roop/pts_rescale.py:35,46,94` (`rescale_pts`, `rescale_all`, `validate_export_receipt`); no caller | (b) | Call site: `app/roop/finalize_output.py` timestamp rescale and export receipt. Test: `app/tests/test_p6_pts_rescale.py`. |
| J3 | P6D | FCPXML/EDL/OTIO interchange not built | none | (d) | Scope decision. |
| J4 | P6D | HDR/colour not covered by new module | none | (d) | Scope decision. |

## Counts

| Class | Count | Rows |
|---|---|---|
| (a) already fixed | 3 | A3, F1, F4 |
| (b) code fix needed | 10 | A1, C4, D1, D4, E3, G2, H1, H3, I1, J2 |
| (c) needs owner data, hardware, models, or a browser/human run | 12 | A2, A5, B1, B3, C2, C3, D3, E5, F2, F3, G1, J1 |
| (d) policy or scope decision | 14 | A4, B2, C1, D2, D5, E1, E2, E4, G3, H2, I2, I3, J3, J4 |
| Total | 39 | |

## Three most important code fixes

1. **G2 + H1 + I1 + J2**: four P6 modules (`render_plan`, `queue_transitions`, `review_events`, `pts_rescale`) have no production caller. Wire each one into the call sites listed in the table.
2. **E3**: verify `RecoveryDesk.jsx` field names against `checkpoints.summarize` (`app/routes_projects.py:223`).
3. **D1**: wire `fitRect` and `toBacking` into `Stage.jsx` and `Loupe.jsx`, or delete them.

Also: receipts A1 and A3 are stale. Typecheck can run now, and `acceptSnapshot` already has a consumer.
