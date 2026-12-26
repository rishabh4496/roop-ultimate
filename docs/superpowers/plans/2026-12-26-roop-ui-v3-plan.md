# React UI 3.0 plan

Read first: `AGENTS.md`, `docs/UI_V3_DESIGN_SYSTEM.md`, `docs/UI_2027_CONTRACTS.md`, the spec beside this file.

Each helper gets its own worktree (made by the harness, not by hand) and one row below. Two helpers per provider at most.

| Round | Helper | Owns |
|---|---|---|
| 1 | CW-C1 (Opus) | `src/App.tsx`, `src/main.tsx`, `src/styles/**`, `src/ui/**`, `src/shell/**` except `DropOverlay.tsx` |
| 1 | CW-C2 (Opus) | `src/engine/**`, `src/state/**`, `scripts/types-export.mjs`, `scripts/atier-export.mjs`, unit checks `.render-check/unit-engine*.ts` |
| 1 | CW-L1 (Luna) | `src/viewport/**`, `src/motion3d/**`, `app/routes_frames.py`, `app/routes_engine3d_preview.py`, `.render-check/unit-viewport*.ts` |
| 1 | CW-L2 (Luna) | `src/studio/timeline/**`, `src/studio/roto/**`, `src/telemetry/**`, `.render-check/unit-timeline*.ts` |
| 1 | CW-H1 (Helium) | `desktop-tauri/**`, `src/desktop/**`, `src/shell/DropOverlay.tsx`, `app/routes_desktop_bridge.py` |
| 1 | CW-H2 (Helium) | `scripts/verify-offline.mjs`, `.render-check/render-*.mjs`, `.render-check/run-module.mjs`, `e2e/**`, `app/tests/test_ui_v3_capability.py`, `app/tests/test_ui2027_bridges.py`, `.github/workflows/ci.yml` |
| 2 | CW-C1 | screens Studio, Editor, Face Manager, Live |
| 2 | CW-C2 | screens Batch, Library, Models, Outputs, History, Settings |
| 2 | Luna, Helium | review of pillar 2 and pillar 3 |
| 3 | Orchestrator | merges, `app/api.py`, `update_manifest.json`, gates, audits, push |

Unit checks are `react-ui-v3/.render-check/unit-*.ts`, run by `npm run test:unit` through Vite so aliases resolve. They use `node:assert`.
