# P5D - Motion, diagnostics, two-step actions and the render governor

**Disposition:** `PASS_WITH_LIMITS`. The receipt (`P5D.json`) and the ledger are unchanged; this file records the follow-up of
2026-12-22 (branch `v5-p5d-motion`, on top of `v5-p5c-styles`) and is not a new receipt.

## Faults found and fixed

- **Zones and brush masks on clips wider than 1280 px were saved in the wrong place** when they were drawn on the raw frame: before a first preview,
  after a failed one, or during a render. The engine sends that frame reduced to 1280 px, and the page took the picture's size for the frame's. On a 4K
  clip a zone landed at a third of its position. The target list now carries the media's own `width` and `height` (`app/api.py`), and
  `frameSize` (`preview/pixelMath.js`) uses them, also for phone clips stored on their side. Rulers, loupe and tracker marks had the same error.
  Zones saved earlier in the reduced coordinates are not converted: nothing in them says which kind they are.
- **Start could delete earlier renders without a word.** "Clear output folder before each run" is on by default in the engine. The render panel now says so
  above Start, with a button that turns it off.
- **A press outside the picture no longer starts a zone or a stroke on its edge.**
- **The A/B flicker went up to 4 Hz;** the fastest choice is now 3 Hz, the limit of WCAG 2.3.1.

## Motion governor (`src/fx/motionGovernor.js`)

One place decides how much the page may move. Requested: Signature, Studio Quiet or Instant. The system's reduced-motion setting wins and is followed
while the page is open. During a render, a TensorRT compile or its check, Signature becomes Quiet at once; it returns after the engine has been idle for
3 s. An engine that stops answering during a render still counts as busy. The style drawer says why. Quiet stops every loop that only decorates and the
background canvas; bars and spinners stay. The governor changes no engine setting and sends nothing.

A hidden tab stops playback, live pictures, the monitors' polls and the clock. When the engine stops answering, the render panel says that its numbers are
old and when it was last heard. Pausing and paused are now different words.

## Two-step actions (`src/ui/TwoStep.jsx`)

One dialog replaces the browser pop-up for: deleting outputs, facesets, leftover slices and stored files, clearing the queue, clearing the TensorRT engines, and
re-rendering a slice. It shows what is affected and how large it is, starts on Cancel, and checks when the red button is pressed that nothing has changed.
It runs once and closes when the engine has answered. Escape, a click outside, leaving the screen, or a minute do nothing. While the engine works it can be
hidden, so it never covers Stop; a failure is then a notification. Pause and Stop have no such question. Start keeps its authorization question.

## Looking at a frame

- **Grid > Stages:** the original, the swap alone, the restored swap and the final preview, each stopped by the engine itself (`solo_stage`).
- **Diagnostic layers** say which preview they belong to: frame, time, source, model, restorer, mask, size and setup number.
  The engine does not report the vacated edge or the inner mouth as regions, and the legend says so.
- **Drags** (timeline handles, compare wipe, terminal height) go through `src/ui/drag.js`: one move per frame, and a drag the browser takes away is undone.

## Checks

`e2e/kinetic.spec.js` (13 tests, demo engine), `.render-check/render-twostep.mjs` and `app/tests/test_target_frame_size.py`. The zone test was seen to fail
without the fix. The maths checks cover rotation, crop, letterbox, fractional DPR, a checkerboard at three zooms, and the critically damped curve
against its closed form.

On the real engine a 3840x2160 test card (no people) read 0-3840 on the rulers, and a zone was saved at the pixels it was drawn on.

| Check | Result |
|---|---|
| Lint, 337 render checks, build, `verify:offline`, generated types and controls | passed |
| Browser tests with the demo engine, every spec, final build | 153 passed, 0 failed |
| Every screen on the real engine (`live-smoke.spec.js`) | passed |
| Full non-GPU backend suite | 10,014 passed, 73 skipped, 3 failed; all three were WinError 145 on removing a temporary folder and pass alone |
| Quality lock (`make_quality_lock.py --check`) | matches |

Start-up download, gzip: 355,150 B (351,844 B before).

One independent read-only review (Haiku). It found that a press in the last instant could run after the time limit, and that a long wait left the dialog over the
page; both are fixed.

## UNVERIFIED / NOT RUN

- What the motion costs during a real render: frames per second in Signature, Quiet and Instant were not measured, so the 2% limit is not established.
- Stages and the diagnostic layers with a real face on the real engine. That needs a clip of someone who has agreed.
- The hidden-tab behaviour has no test of its own.
- Timecodes come from the average frame rate; the page has no per-frame times. The frame line says so when pointed at.
- Pop-ups that remain: resetting settings, loading or resuming a project, scanning people again, merging people, deleting a preset, authorization.
- A person using a screen reader or real touch; the type check (TypeScript is not installed here).
