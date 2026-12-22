# P5B - Shell, docking and accessibility

**Disposition:** `PASS_WITH_LIMITS`. The receipt (`P5B.json`) and the ledger are unchanged; this file records the follow-up of
2026-12-22 (branch `v5-p5b-shell`, on top of `v5-p5a-state`) and is not a new receipt.

The shell, the routes and the docking (`src/ui/Split.jsx`) already met the brief and were kept. No dependency was added. These defects were
measured on all 11 screens and fixed:

| Defect | Now | Test |
|---|---|---|
| The style switcher sat off the top of the page, or under the terminal bar with effects off | in the top bar; its drawer opens inside the window, Escape returns the focus | `accessibility.spec.js` |
| Arrow keys did nothing on a focused timeline, In or Out handle | arrows, Shift (10 frames), Home, End; the engine is told once, when the key is released | `accessibility.spec.js` |
| The In and Out handles were controls inside a slider, and the strip cut off the hovered-frame picture | both are siblings of the strip | `accessibility.spec.js` |
| "Start render" was white on pink at about 2.5:1; faint text, terminal and output badges were under 4.5:1 | 4.5:1 or better as drawn, in 12 styles and 4 palettes | `accessibility.spec.js`, `contrast.js` |
| Models was 27 px too wide at 360 px | fits | `accessibility.spec.js` |
| Scene markers, chips, sliders, a History button and the terminal toggle were under 24 px | at least 24 px | `accessibility.spec.js` |
| The frame line and the view switch overlapped in a narrow viewport | they never meet | `accessibility.spec.js` |
| A hidden "skip" button pushed the whole page down 24 px | the header starts at the top | `accessibility.spec.js` |
| Switches and sliders lost their fill in high-contrast mode | drawn in system colours | `accessibility.spec.js` |
| No test covered a job from an empty engine | media, face, person, preview, pre-flight, start through the page | `zero-start.spec.js` |

Sizes covered: 360x800, 640x360 (1280x720 at 200% page zoom), 768x1024, 1280x720, 1600x960, 1920x1080.

## Offline

- `npm run verify:offline`: no external URL in 214 files. Fonts are bundled (Geist, JetBrains Mono; SIL OFL 1.1).
- Browser: no screen makes a request to another machine, opens a pop-up or registers a service worker (demo engine and real engine).
- Real engine with `ROOP_OFFLINE=1`: it had no connection to another machine when looked at once, idle. This is not an egress-denied run.

## Baseline (production build, demo engine, this PC, median of 9)

| | Before (`e657645`) | After |
|---|---|---|
| Start-up download, gzip (JS + CSS named in `index.html`) | 343,526 B | 344,179 B |
| All JS / CSS, gzip | 419,820 / 32,747 B | 420,228 / 33,020 B |
| Page load to a usable timeline | 257 ms | 269 ms |
| Click to Batch / Settings / Studio | 201 / 211 / 205 ms | 206 / 206 / 201 ms |

The differences are within run-to-run noise; there is no budget yet.

## Gate

| Check | Result |
|---|---|
| Lint, render checks, build, `verify:offline`, generated types and controls | passed |
| Browser tests with the demo engine, every spec, final build | 113 passed, 0 failed |
| Every screen on the real engine (`live-smoke.spec.js`) | passed: no error, no failed or outside request |
| Full non-GPU backend suite | 10,014 passed, 73 skipped, 3 failed, see below |
| Quality lock (`make_quality_lock.py --check`) | matches |

Of the three failures, one was temporary-folder cleanup and passes alone. The other two were real and older than this stage: the P5A commit
changed `react-ui-v2/package.json` without regenerating `update_manifest.json`. It is regenerated here, and both pass.

The new checks fail on the build before this change, except the outside-request one, which guards what already held.

One independent read-only review (Haiku) of the code. It found the squeezed filmstrip, Home and End meaning different frames, lost steps on a held
key, and weak spots in the new tests; all are fixed.

## UNVERIFIED / NOT RUN

- A person using a screen reader, real touch, and text-only zoom at 200%.
- Type check: TypeScript is not installed here.
- The real engine with outbound traffic blocked, and a real preview or render through the page.
- `Previous style` and `Next style` buttons show from 1536 px up; below that the drawer and `Alt [` / `Alt ]` do the same.
