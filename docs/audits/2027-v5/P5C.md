# P5C - Twelve workstation styles

**Disposition:** `PASS_WITH_LIMITS`. The receipt (`P5C.json`) and the ledger are unchanged; this file records the follow-up of
2026-12-22 (branch `v5-p5c-styles`, on top of `v5-p5b-shell`) and is not a new receipt.

Before this change the twelve styles were colours and corners on one layout. Now each is its own arrangement of the same page.

## How it works

- `src/ui/workstations.js` holds one descriptor per style: the Studio's CSS grid map, which way each splitter works, default sizes and folds,
  where the navigation goes, typefaces and motion (a spring's mass, stiffness and damping are sampled into a CSS `linear()` curve).
- `src/styles/workstations.css` holds each style's surfaces, corners, slider and switch look, press, and high-contrast rules.
- The regions are the same DOM nodes in every style. A switch changes the grid map, so nothing remounts and no request is sent.
- Sizes and folds are stored per style (`src/studio/studioLayout.js`). 01 keeps the key the Studio already used; damaged values fall back.
- The drawer's thumbnails are drawn from the same maps.
- The layouts apply from 1024 px (the Studio stacked below 1280 px before). Below that every style is one column.

| Style | Layout (1600 px) | Navigation |
|---|---|---|
| 01 Obsidian Reference | cast, picture over timeline, tools | dock |
| 02 Liquid Glass Spatial | separate glass islands, timeline across the full width | dock |
| 03 Industrial Hardware | picture left, cast and tools side by side on the right; dials beside the sliders | dock |
| 04 Swiss Broadcast Grid | timeline with a large timecode across the top, three columns below | rail |
| 05 Cinema Colorist Theater | picture first, both sides folded to rails, timeline and layout bar at the bottom | dock |
| 06 Avionics HUD | status bar on top, one right-hand rack with cast over tools | icon rail |
| 07 Machined Titanium | timeline above the picture between two bays | rail |
| 08 Ceramic Daylight | charcoal cards on light stone, cast as a row of cards at the bottom | dock |
| 09 Modular Patch Rack | the engine's S1-S4 stages as modules on top, sides exchanged | icon rail |
| 10 Monolith Brutalist | cast and tools both left, picture right, full-width timeline | rail |
| 11 Sumi & Washi | picture first, side panels open as drawers over it | dock |
| 12 Kinetic Blueprint | cast beside the timeline, fixed inspector, rulers in frame pixels | icon rail |

Rails need 1280 px; narrower windows get the dock. A navigation place the user chose wins over the style. A stored "dock"
from before this change does not count: it was the default and was written with every other appearance setting. The S1-S4 modules show only
what the engine reports: with no render they are idle and their meters are empty.

A style that starts folded (05, 11) showed Focus as off while its layout was already on, so pressing it opened the panels. Fixed.

## Fonts

The proposed families that are not in the repository (Inter, Space Grotesk, Barlow Condensed, IBM Plex Mono, Instrument Serif) were not downloaded.
Each style uses a different pairing of fonts the operating system has, with the bundled Geist and JetBrains Mono behind them. On a PC without
those fonts several styles share a typeface.

## Checks

`e2e/workstations.spec.js` (demo engine) and `.render-check/render-workstations.mjs`:

- 12 styles x 11 screens = 132 cells at 1600x960: opens, a real control answers, focus is drawn, nothing runs off the side, text contrast as drawn,
  no console error, no request to another machine.
- No two styles place the regions alike at 1600 and 1200 px, and no region covers another.
- 360x800, 640x360 (200% zoom), 768x1024, 1024x768 and 1280x720: Start, the picture and the navigation stay in reach in every style.
- Twelve switches during a render: the same nodes, focus, frame and Stop button, and no request.
- The render request is the same in all 12 styles, apart from its random id.
- Idle, pressed, disabled, selected, active, paused, stale, error and verified are drawn and readable in every style; a press never moves the button.
- Blueprint ruler ticks are within 1.5 px of the frame pixel they name, at fit and at 100%.

## Gate

| Check | Result |
|---|---|
| Lint, render checks, build, `verify:offline`, generated types and controls | passed |
| Browser tests with the demo engine, every spec, final build | 140 passed, 0 failed (113 older, 27 new) |
| Every screen on the real engine (`live-smoke.spec.js`) | passed |
| Full non-GPU backend suite | 10,015 passed, 73 skipped, 2 failed, see below |
| Quality lock (`make_quality_lock.py --check`) | matches |

The two failures were `test_aux_canary` and the autosave test in `test_project_io_nle`. No file under `app/` changed in this stage. The first passes
alone. The second fails now and then on its own as well: Windows had not yet released a file when the test removed its temporary folder.

Start-up download, gzip: 351,844 B (344,179 B before). All JS / CSS, gzip: 424,222 / 36,661 B (420,228 / 33,020 B before).

One independent read-only review (Haiku). It found the large button in style 10 at the wrong height, a stored default that pinned the navigation to the
dock for existing users, and five tests weaker than their titles; all are fixed.

## UNVERIFIED / NOT RUN

- Review of the styles by a person. The pictures were looked at by the author only.
- The proposed fonts, see above.
- The cost of the styles during a render on real hardware. Blur is off while a render runs.
- Undo and brush strokes across a switch are kept by design (nothing remounts) but have no test of their own.
- The dial in 03 shows the value; the slider beside it is what you operate.
- A person using a screen reader or real touch; the type check (TypeScript is not installed here).
