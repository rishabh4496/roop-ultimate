# V5 UI handoff (P5A-P5F)

React UI 2.0 (`react-ui-v2/`), served at `/v2/` and the default at `/`. State on 2026-12-22, branch `v5-p5f-ui-verify`. Results and commands: `P5F.md`.

**Evidence levels.** L1: a pure check of the code. L2: the real page in a browser against the demo engine. L3: the real page on the real engine
(RTX 4070, TensorRT). L4: a real render of real media, checked from the file. Nothing in the UI is at L4 yet.

## What each part does and how far it is proven

| Part | Code | Proof | Level |
|---|---|---|---|
| One command per press, status order, previews that match their settings (P5A) | `engine/transactions.js`, `run.js`, `studio.js` | `render-transactions`, `render-state-races`, `render-oracle`, `run.spec`, `readiness.spec`, `zero-start.spec` | L2 |
| Shell, docking, keyboard, contrast, zoom (P5B) | `App.jsx`, `ui/Split.jsx` | `shell.spec`, `layout.spec`, `accessibility.spec` | L2; opens on the real engine: L3 |
| 12 styles, each its own layout (P5C) | `ui/workstations.js`, `ui/StyleDeck.jsx` | `workstations.spec`, `render-workstations` | L2 |
| Permission question in the page, asked once a person is picked (P5F) | `engine/ask.js`, `consent.js`, `ui/TwoStep.jsx` | `render-authorization`, `render-preview-consent`, `workflow.spec` | L3 up to the question; the answer: L2 |
| Motion governor, two-step questions, frame coordinates (P5D) | `fx/motionGovernor.js`, `ui/TwoStep.jsx`, `studio/preview/pixelMath.js` | `kinetic.spec`, `render-twostep`, `render-oracle` | L2; coordinates on a 4K card: L3 |
| Model Center and "cannot run here" (P5E) | `screens/ModelCenter.jsx`, `modelCapability.js`, `app/roop/engine_inventory.py` | `workflow.spec`, `render-model-center`, `test_p5e_model_readiness` | L3 |
| Refusing a render that cannot be signed (P5E) | `publication_blocker` in `app/routes_output.py` | `test_p5e_model_readiness` | L1 |
| Observatory, Review, file check, unfinished renders (P5E) | `screens/RenderObservatory.jsx`, `ReviewDesk.jsx`, `a/OutputCheck.jsx`, `RecoveryDesk.jsx` | `workflow.spec`, `render-review-desk`, `render-recovery-desk` | L2 |
| Log search and a copy without names or folders (P5E) | `fx/TerminalDock.jsx`, `screens/redact.js` | `workflow.spec`, `render-review-desk` | L2 |

## What the later stages can rely on

Status comes from `GET /api/progress`, or the same record over `/ws/telemetry`. A client must:

- take a record only when `snapshot_epoch` is a run of the engine it has not left behind and `snapshot_seq` is higher than the last one (`acceptSnapshot`); gaps are normal;
- read `runtime.frame_progress` as `{done, total}` and show unknown unless both are whole numbers, `total > 0` and `0 <= done <= total` (`frameRatio`);
- treat a full count as "frames done". Only the receipt check (`POST /api/provenance/verify`) says that a file is verified;
- count elapsed time from `started_at`, and show `runtime.provider`, `model` and `precision` as what is active, not what was asked for.

Frames a render left alone, by reason: `GET /api/quality/exceptions` (last render only, until the engine restarts). What can run: `GET /api/models/engines`.
What a render reports for P8: `runtime` holds `fps`, `eta_s`, `gpu`, `vram`, `cpu` and `memory`.

The page adds no work to the engine beyond one status poll or socket, and stops its own loops, polls and playback in a hidden tab.

## Baseline

| | Final build |
|---|---|
| Downloaded before the first screen, gzip | 356,809 B (356,271 B after P5E) |
| All scripts / all styles, gzip | 434,547 B / 37,192 B |
| Two contact sheets, 12 styles by 11 screens | kept outside git; hashes in `P5F.md` |

The cost of motion while a render runs has not been measured.

## Environments

| Environment | State |
|---|---|
| Windows 11, Chromium, reduced motion, demo engine | every browser test |
| Same, real motion | `kinetic`, `run` and `workflow` specs |
| Microsoft Edge, demo engine | `shell`, `kinetic` and `workflow` specs |
| Embedded browser (Claude desktop pane), real engine, RTX 4070 | used by hand |
| Widths 390 to 1920 px, 200% zoom, forced colours | tested on the demo engine |
| Firefox, Safari, RTX 3060 laptop, phone or tablet, screen reader | not tested |

## Going back

The 1.0 page is still built and served at `/v1/`; `Settings` and projects are shared, so switching back loses nothing. Each stage is its own branch on top
of the last (`v5-p5a-state` to `v5-p5f-ui-verify`), so a stage can be dropped by reverting its commits from the top. No stage changed the format of saved settings,
projects or facesets. Style, panel sizes and motion choice live in the browser only.

## Open

- A real render started from this page, watched to its verified file, with a clip of someone who has agreed.
- What motion costs during a real render, on the 4070 and on the 3060.
- A person's review of the 12 styles, a screen reader, real touch, text-only zoom.
- Installing or repairing models from the page.
