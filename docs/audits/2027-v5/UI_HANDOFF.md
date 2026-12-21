# V5 UI handoff (P5A-P5F, lenient gate)

React UI v2 (`react-ui-v2/`). Verified locally on 2026-12-21: `npm run lint`, `npm run test:render-checks` (216 PASS lines, 0 FAIL),
`npm run build`, `npm run verify:offline` (213 files, no external URL). **Not verified:** `npm run typecheck` (TypeScript is
not installed), Playwright e2e, any live-engine or live-browser behaviour, the 120-cell style tour, hardware overhead runs.

## What exists now
- **P5A** `src/engine/transactions.js`: `jobPhase` (COMPLETED shows as `completed_unverified`), `acceptSnapshot`, `previewIsCurrent`
  (used by `studio.js requestPreview`). `acceptSnapshot` has no consumer until the engine sends a snapshot seq/generation.
- **P5B** skip-to-content link and `main` landmark in `App.jsx`; Model Center registered as an 11th screen (`Alt M`).
- **P5C** `src/ui/workstations.js` + `StyleDeck.jsx` (header): 12 token-tier styles, `Alt [` / `Alt ]`, persisted. Not layout adapters.
- **P5D** `src/fx/motionGovernor.js` (Signature / Studio Quiet / Instant, reduced motion wins), `src/fx/detent.js` (opt-in audio),
  `src/engine/twoStep.js` (used by Outputs bulk delete), `src/studio/preview/pixelMath.js` (`screenToImage` used by `Loupe.jsx`;
  `toBacking`, `fitRect`, `imageToScreen` have no caller yet).
- **P5E** `ModelCenter.jsx` + `modelCapability.js` (read-only capability join), `RenderObservatory.jsx` + `observatory.js` and
  `RecoveryDesk.jsx` and `ReviewDesk.jsx` (all read-only, on the Outputs screen; Review Desk derives items from `/api/history`, which has no per-frame data).

## Open
Backend snapshot seq/idempotency (P5A), docking and contrast audits (P5B), layout-topology styles and bundled fonts (P5C),
kinetic instrumentation / diagnostic sweep / render-governor telemetry (P5D), install/repair flow, S1-S4 stage
lanes, per-frame QC endpoint (P5E), Python oracle port and independent UI review (P5F).
