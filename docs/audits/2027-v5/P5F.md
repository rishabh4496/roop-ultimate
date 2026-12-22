# P5F - Independent UI check and handoff

**Disposition:** `PASS_WITH_LIMITS`. The receipt (`P5F.json`) and the ledger are unchanged; this file records the follow-up of
2026-12-22 (branch `v5-p5f-ui-verify`, base `6a55827`) and is not a new receipt. The handoff itself is `UI_HANDOFF.md`.

## Faults found and fixed

- **No swap could be started in an embedded browser.** The permission question was a browser pop-up. Embedded browsers block those and answer "no", so
  every preview, render, resume and live start was refused. All questions are now asked in the page (`engine/ask.js`, `ui/TwoStep.jsx`), and a
  test fails if a browser pop-up is used again. The wording of the permission has not changed.
- **The permission question could name the wrong person.** With the second of two people picked, it showed the first one's name. It now uses the names on screen.
- **It was asked before anyone was picked,** and hid the face labels needed to pick. It now comes once a person is picked. After a no, the picture says "Preview not
  authorized" with "Ask again".
- **A yes could reach another render.** If the render ended while the resume question was open, the answer now does nothing.
- **"Delete from history" deleted at the first click.** It asks first.
- **A second tab kept old settings** and would have rendered with them. It reads them again when you go back to it; an unsaved edit there wins.
- **Outputs crashed on a history answer of the wrong shape.**
- **Nine screens had two main headings,** and two kinds of fold button showed no keyboard focus.

The history, second-tab, heading and focus faults were found by the independent reviewer; the others by using the page on the real engine and by the new tests.

## Independent review

One Haiku reviewer that wrote none of this code drove the previous build with its own script. Passed: cold start, all screens at 1280 x 720 and 390 x 844 without
sideways scroll or cut-off buttons, no request to another machine, names on 80 of 80 Tab stops, reload during a render, engine loss and return. Its four findings are
fixed above. It did not reach slow answers and malformed answers; both are now tests written by the author (`workflow.spec.js`).

## Checks

Windows 11, Node 26.13.0, React 19.2.7, Vite 8.1.0, Playwright 1.64.0, Python 3.10.18, RTX 4070. From `react-ui-v2/` unless noted.

| Check | Result |
|---|---|
| `npm ci --offline --ignore-scripts` in clean copies, root and `react-ui-v2` | exit 0 (107 and 67 packages) |
| `npm run lint`, `typecheck` (root and here), `types:check`, `atier:check`, `build`, `verify:offline` | exit 0 |
| `npm run test:render-checks` | 406 passed, 0 failed |
| `npm run verify:atier`, against the running engine | 60 settings round trips passed |
| Playbook oracle, as given (sha256 `2ae6d54a...`) | 6 passed |
| Oracle numbers against the shipped code: `render-oracle.mjs`, `test_p5f_ui_oracle.py` | passed |
| API, settings and serving contract tests from the packet | 81 passed |
| Every browser spec, Chromium, demo engine, final build | 171 passed, 0 failed |
| `shell`, `kinetic`, `workflow` in Microsoft Edge, build before these fixes | 33 passed |
| `kinetic`, `run`, `workflow` with real motion, build before these fixes | 32 passed |
| `live-smoke` on the real engine, build before these fixes | 1 passed |
| Full non-GPU backend suite | 10,031 passed, 2 failed: WinError 145 on removing a temporary folder; both files pass alone |
| `face_engine/tests`, not GPU | 130 passed, 5 skipped, 1 failed (below) |
| `make_quality_lock.py --check` | match |

On the real engine, a clip and a faceset were loaded through the page, both faces were found, one was picked, and the permission question came up correctly.
It was not answered: that is the user's statement to make.

Evidence outside git: two contact sheets of 12 styles by 11 screens, sha256 `ac2cdc58...` and `4dfafd94...`, made on the build before these fixes. Looked through
at sheet size: no blank or broken screen.

## Known failure, not from this work

`face_engine/tests/test_modern_stages.py::test_zero_copy_engine_and_hybrid_masker` fails when `app/models/xseg_3.onnx` is present: the approval rule refuses that file,
and the test expects it to load. It came with `1d1e851`.

## UNVERIFIED / NOT RUN

- A real preview or render started from the page, and its verified file.
- What motion costs during a real render, on the 4070 and on the 3060.
- Firefox (not installed), a screen reader, real touch, text-only zoom, a person's review of the 12 styles.
- Two tabs on the real engine. On the demo engine, a second tab still shows old settings while both windows are in view, until it is clicked.
