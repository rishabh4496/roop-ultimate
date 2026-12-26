# React UI 3.0 design system

2026-12-26. Applies to `react-ui-v3/`. Tokens live in `react-ui-v3/src/styles/app.css`; this page says what they mean.

## Direction (Unslop, build mode)

- **Product.** A desk where one person swaps, checks and renders faces in video on their own GPU.
- **Character.** Machined, exact, unhurried.
- **World.** A colour-grading suite: a lens barrel with engraved distance marks, a control surface, tally lights.
- **Moments.** (1) The picture itself: everything around it is neutral grey, so skin tones can be judged. (2) The 3D head on the empty
  Studio stage: a dark machined form with a measured wireframe, lit by one lamp that follows the pointer.
- **Signature.** The **witness mark**: the small yellow triangle on a lens barrel that points at the engraved scale. It marks the
  playhead, the value of every slider, and the current page. It appears nowhere else.

## What UI UX Pro Max contributed

The generator was run twice (`--design-system --density 9 --motion 6 --variance 4`). It matched a landing page: indigo primary,
Be Vietnam Pro, soft shadows. Those are off-topic for a workstation and the first is banned by the brief, so palette and type were
**not** taken from it. Kept from its data: dark editor frame around a vivid picture (Photo Editor / Video Editor rows), density
9 (8 to 32 px spacing), status colours never alone, pause live tickers, and its delivery checklist (below).

## Colour

Two chassis, switched in the style deck (`data-chassis`): **Carbon** (default) and **Surround**, the 18% grey colourists grade against.

| Token | Role |
|---|---|
| `--chassis` `--panel` `--raised` `--lifted` | Depth by surface step: window, pane, control, hover or selected |
| `--well` | Recessed: inputs, slider tracks, canvases |
| `--line` `--line-strong` | Hairline between panes; the edge of a control |
| `--text` `--text-2` `--text-3` | Primary, secondary, captions. All reach 4.5:1 on every surface step |
| `--engrave` | The one accent: witness mark, selection, focus ring. Never a surface, never a button fill |
| `--key` `--on-key` | The primary button: off-white with dark text. One per screen region |
| `--tally-program` | A render or camera is running, or something failed. Always with a word |
| `--tally-ready` | Ready, passed. Always with a word |
| `--caution` | Needs attention. Always with a word |
| `--series-1..3` | Charts: the tracked line is yellow, the rest are quiet |

No raw hex in components. No hue gradients, coloured shadows, glows or blurred colour behind content.

## Type (all bundled, no CDN)

| Use | Face | Setting |
|---|---|---|
| Screen names, pane titles | Archivo Variable | `font-stretch: 112%`, 600, sentence case. Panel lettering, not a headline |
| Controls, copy | Geist Variable | 13 px / 18 px, 400 and 500 |
| Numbers, timecode, ids, paths | JetBrains Mono Variable | 12 px, `tabular-nums` |

Sizes: 11 (axis ticks only), 12, 13, 15, 18, 24. No uppercase tracked labels, no italic, no gradient text, no negative tracking under 18 px.

## Space and shape

- 4 px grid. Controls 28 px tall (32 for the primary button), rows 32, pane padding 12, pane title bar 32.
- **Panes, not cards.** The workstation is edge to edge; panes meet on hairlines. A card (`--radius-card`) is only for a thing
  you can pick up: a face, a clip, an output. Never a card inside a card.
- Radii: control 5, card 8, floating sheet 12.
- Only things that float over the picture (HUD, palette, menus, sheets) get glass: panel at 82% with a 12 px blur and one neutral shadow.
- Hit areas are at least 24 x 24 with 8 px between small targets.

## Shell

- **Header, 40 px:** product name, clip name, engine state (tally + word), run controls, command palette, notices, style deck.
- **Page bar, 40 px, at the bottom:** ten pages in one row with label and icon, `Alt+1` to `Alt+0`. The witness mark slides
  between pages (`layoutId`). Live machine figures on the left, terminal on the right.
- **Studio:** bin (cast, clips, people) left, picture centre, inspector right with one section open at a time, timeline full width below.
- Under 1100 px the bin and the inspector become sheets.

## Motion

One curve (`--ease`), three durations: 90 ms feedback, 180 ms state, 280 ms entering. Leaving is faster than entering.

- Page change: 180 ms fade with an 8 px slide in the direction of travel along the page bar.
- Media and face cards tilt up to 4 degrees towards the pointer, with one light sweep. Not on controls.
- Buttons move 1 px down on press. The primary button leans up to 3 px towards the pointer (magnetic); others do not.
- 3D: pointer parallax and a slow drift. All of it runs through `governedLoop()` and stops dead while a render runs, the window is
  hidden, or reduced motion is asked for.
- Tiers: **Cinematic** (everything), **Balanced** (default: no tilt light, 3D at half resolution), **Lite** (no decorative motion).

## Copy

Sentence case. Say what happens: "Start render", then "Render started". No exclamation marks, no "AI-powered", no emoji.
Errors say what failed and what to do next. Empty states offer the next action. A disabled control says why.

## Banned

Purple, indigo or rainbow gradients; sparkles; glow borders; marketing heroes; pill spam; emoji; grey-on-grey card soup; dead
buttons; made-up chart data; unlabelled controls; anything from 1.0 or 2.0's CSS, markup or layout; remote fonts or scripts.

## Delivery checklist (UI UX Pro Max sections 1 to 3, desktop web)

- [ ] Text at least 4.5:1, control edges and focus ring at least 3:1, on both chassis
- [ ] Every icon-only button has a name; decorative icons are hidden from the accessibility tree
- [ ] Keyboard reaches everything in reading order; the focus ring is visible and never covered by a bar
- [ ] Every drag has a keyboard or button alternative (timeline, roto handles, wipe, reorder, splitters)
- [ ] State is never colour alone
- [ ] Loading, empty, error and disabled states exist for every panel that fetches
- [ ] Destructive actions go through the two-step dialog
- [ ] Reduced motion leaves a complete, still interface
- [ ] No layout shift when data arrives; lists over 50 items are virtualised
- [ ] Usable at 1280 x 720, 1440 x 900 and 1920 x 1080 with no page scroll in the Studio
