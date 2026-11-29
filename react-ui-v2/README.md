# React UI 2.0

A new client for Roop Ultimate's engine. It has its own studio (a new viewport and timeline), batch
queue, faceset library, models and settings screens, and its own design system, a ray-traced 3D
horizon, a terminal dock and 3D transitions. None of React UI 1.0's visuals are used.

It reaches the engine through React UI 1.0's **logic** modules: the API client, the telemetry and
queue hooks, and the pure selection builders. They are imported through the `@engine` alias
(`vite.config.js`), so the engine contract has one source.

The full record, including what was and was not verified, is in
[`docs/UI_V2_VISUAL_AUDIT.md`](../docs/UI_V2_VISUAL_AUDIT.md).

## Run it

Pinokio opens React UI 2.0 by default. The backend serves it at **`/`** and **`/v2/`**.
Open **`/v1/`** for React UI 1.0. Pinokio builds both clients and checks the 2.0 build before starting.

```bash
npm ci
npm run build        # dist/, served by app/api.py at /v2/
ROOP_API_PORT=<backend port> npm run dev   # dev server proxying /api, /ws and /outputs
```

`react-ui/node_modules` is not needed: the deduped packages resolve from this folder.

## Layout

| Path | What |
|---|---|
| `src/engine/` | `payload.js` (pure: swap, preview and queue bodies; readiness), `studio.js` (state and every engine action), `run.js` (render state, Start/Pause/Resume/Stop, socket and poll) |
| `src/studio/` | Studio: `Studio.jsx` (resizable three-column workspace), `Viewport.jsx` + `preview/` (zoom, pan, minimap, guides, loupe, snapshot, fullscreen), `Timeline.jsx`, `Panels.jsx` + `panels/` (accordion cast, media, people, pipeline, look; presets; undo/redo; A/B setups), `RunDeck.jsx` |
| `src/screens/` | Batch, Library, Face Manager (builder, pose radar, Morph Lab), Models, Editor, Outputs, History, Settings, System, Live; shared helpers in `screens/a/` and `screens/b/` |
| `src/shell/` | Status bar, notification centre, shortcuts sheet, command-palette data, appearance and performance prefs, global drop zone, side rail |
| `src/fx/` | Horizon, terminal, boot sequence, FX panel, transitions, and `effects.jsx` (panel, ticker, split text, meteors, marquee, dock, pipeline beams) |
| `src/ui/` | Form primitives, `Split.jsx` (the splitter), toasts, `FrameImg` (a frame that retries while the engine is busy) |
| `src/styles/` | `app.css` is the design system; `layout`, `preview`, `studio`, `shell`, `screens-a`, `screens-b` hold each area's own classes (prefixes `lay-`, `pv-`, `st-`, `sh-`, `sa-`, `sb-`) |

Keys (press `?` for the full sheet):
- Alt+1-9, Alt+0: switch screens. Ctrl+K: command palette. Ctrl+\`: terminal.
- Studio: F focus layout, T theater layout, Ctrl+Z / Ctrl+Shift+Z undo and redo a setting.
- Viewport (pointer over it): 0 fit, 1 / 2 / 4 zoom, +/- zoom, Space-drag pan, hold \ to peek the original, L loupe, G guides, Shift+F full screen.
- Gutters: drag, or focus and use the arrow keys (Shift for 10x), Home/End, Enter or double-click to reset. Layout is saved per browser (`roop.v2.layout.*`).
- On the timeline: ←/→ (Shift for ±10 frames), Home/End, I/O, Space.

## Checks

```bash
npm run test:render-checks   # payload builders + effects logic
npm run lint
npm run build && npm run test:e2e   # browser tests on the built app + 1.0's mock server
npm run test:e2e:live        # the same actions on the REAL engine (opt-in, renders on the GPU)
```

`test:e2e` (`e2e/playwright.config.js`) serves `dist/` with `vite preview` at `/v2/` in front of
`react-ui/mock-server`, and refuses to run on a build older than `src/`, `react-ui/src` or the
settings schema. Where the mock's answer differs from the engine's (the faceset library, model
integrity, `/outputs` files), `e2e/fixtures.js` answers with the engine's shape instead.
Set `ROOP_E2E_BROWSER=chrome` to use a system Chrome installation.

`test:e2e:live` (`e2e/playwright.live.config.js`, `ROOP_V2_LIVE_URL`, default
`http://127.0.0.1:42003`) needs an idle backend, no runnable queue jobs, output clearing disabled,
a time-stamped output template, and a selected video, target person and source. It checks Pause,
Resume and Stop, keeps a complete 30-frame render and any stopped output, adds and removes one
queue job, and restores the target's In/Out. Use a disposable target and source.

`app/tests/test_default_client_capability.py` walks this client's import graph. It fails if a route
the workstation needs is unreachable, or if a 1.0 component or stylesheet is imported.
