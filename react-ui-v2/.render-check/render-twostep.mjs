/**
 * P5D pure checks for the two-step commit reducer and the preview pixel math, through Vite's resolver:
 *
 *   node .render-check/run-module.mjs render-twostep.mjs
 *
 *   * twoStepReducer: arm -> confirm commits only the armed digest, inside the timeout; else IDLE (stale);
 *   * cancel / tick clear an arm; ack and fail only move SUBMITTING;
 *   * pixelMath: image<->screen mapping under rotation, fit, crop and DPR (applied once), and rejection outside.
 */
import { twoStepReducer, initialTwoStep, ARM_TIMEOUT_MS, IDLE, ARMED, SUBMITTING, ACK, ERROR } from '../src/engine/twoStep.js';
import { screenToImage, imageToScreen, fitRect, toBacking } from '../src/studio/preview/pixelMath.js';

let failures = 0;
const ok = (name, cond) => {
  if (cond) { console.log(`  PASS  ${name}`); return; }
  failures += 1;
  console.log(`  FAIL  ${name}`);
};
const near = (a, b) => Math.abs(a - b) < 1e-9;
const same = (p, q) => p && q && near(p.x, q.x) && near(p.y, q.y);

// ---- two-step reducer
const run = (...acts) => acts.reduce(twoStepReducer, initialTwoStep);
const armed = run({ type: 'arm', digest: 'a', now: 1000 });
ok('arming moves IDLE to ARMED with the digest', armed.state === ARMED && armed.digest === 'a');
ok('a confirm with the armed digest in time commits to SUBMITTING', twoStepReducer(armed, { type: 'confirm', digest: 'a', now: 1500 }).state === SUBMITTING);
ok('a confirm after the selection changed is stale: IDLE, nothing committed',
  twoStepReducer(armed, { type: 'confirm', digest: 'b', now: 1500 }).state === IDLE);
ok('a confirm after the timeout is stale: IDLE', twoStepReducer(armed, { type: 'confirm', digest: 'a', now: 1000 + ARM_TIMEOUT_MS + 1 }).state === IDLE);
ok('a confirm without an arm does nothing', twoStepReducer(initialTwoStep, { type: 'confirm', digest: 'a', now: 1 }).state === IDLE);
ok('cancel clears an arm', twoStepReducer(armed, { type: 'cancel' }).state === IDLE);
ok('tick clears an arm only after the timeout', twoStepReducer(armed, { type: 'tick', now: 1001 }).state === ARMED
  && twoStepReducer(armed, { type: 'tick', now: 1000 + ARM_TIMEOUT_MS + 1 }).state === IDLE);
const submitting = twoStepReducer(armed, { type: 'confirm', digest: 'a', now: 1500 });
ok('cancel cannot abort a submitting commit', twoStepReducer(submitting, { type: 'cancel' }).state === SUBMITTING);
ok('arm is ignored while submitting', twoStepReducer(submitting, { type: 'arm', digest: 'c', now: 1600 }).state === SUBMITTING);
ok('ack only lands from SUBMITTING', twoStepReducer(submitting, { type: 'ack' }).state === ACK && twoStepReducer(armed, { type: 'ack' }).state === ARMED);
const failed = twoStepReducer(submitting, { type: 'fail', error: 'disk' });
ok('fail records the error from SUBMITTING', failed.state === ERROR && failed.error === 'disk');
ok('cancel clears an error', twoStepReducer(failed, { type: 'cancel' }).state === IDLE);

// ---- pixel math
const box = { left: 10, top: 20, width: 200, height: 100 };
ok('the top-left corner of the image is inside', same(screenToImage({ x: 10, y: 20 }, box, 400, 200), { x: 0, y: 0 }));
ok('the centre maps to the image centre', same(screenToImage({ x: 110, y: 70 }, box, 400, 200), { x: 200, y: 100 }));
ok('the far edge (x = W) is rejected, not clamped', screenToImage({ x: 210, y: 70 }, box, 400, 200) === null);
ok('a point left of the image is rejected', screenToImage({ x: 9, y: 70 }, box, 400, 200) === null);
ok('a non-finite point is rejected', screenToImage({ x: NaN, y: 70 }, box, 400, 200) === null);
ok('a zero-size box is rejected', screenToImage({ x: 10, y: 20 }, { ...box, width: 0 }, 400, 200) === null);

// rot 90 clockwise: original top-left goes to the top-right of the screen
// displayed box of a 400x200 image turned a quarter: 200 wide, 400 tall
const rot90Box = { left: 0, top: 0, width: 200, height: 400 };
ok('rot 90: the screen top-right pixel is the original top-left pixel', same(screenToImage({ x: 199.5, y: 0.5 }, rot90Box, 400, 200, 90), { x: 0.5, y: 0.5 }));
ok('rot 90: the screen top-left pixel is the original bottom-left pixel', same(screenToImage({ x: 0.5, y: 0.5 }, rot90Box, 400, 200, 90), { x: 0.5, y: 199.5 }));
for (const rot of [0, 90, 180, 270]) {
  const w = rot === 90 || rot === 270 ? 200 : 400;
  const h = rot === 90 || rot === 270 ? 400 : 200;
  const b = { left: 3, top: 7, width: w, height: h };
  const s = { x: 123.5, y: 45.25 };
  const back = screenToImage(imageToScreen(s, b, 400, 200, rot), b, 400, 200, rot);
  ok(`rot ${rot}: image -> screen -> image round-trips`, same(back, s));
}

// fit (letterbox): a 400x200 image in a 300x300 box is 300x150 centred vertically
const fit = fitRect(400, 200, 0, 300, 300);
ok('fit keeps aspect and centres', fit && near(fit.width, 300) && near(fit.height, 150) && near(fit.top, 75) && near(fit.left, 0));
const fitR = fitRect(400, 200, 90, 300, 300);
ok('fit swaps dimensions for a quarter turn', fitR && near(fitR.width, 150) && near(fitR.height, 300));
ok('fit rejects a zero box', fitRect(400, 200, 0, 0, 300) === null);

// crop: the visible half of the width (x in [0.5, 1])
const cropRight = { x: 0.5, y: 0, w: 0.5, h: 1 };
ok('crop: the visible left-middle maps to the image centre-height', same(screenToImage({ x: 10, y: 70 }, box, 400, 200, 0, cropRight), { x: 200, y: 100 }));
ok('crop: the part of the image outside the crop is rejected', imageToScreen({ x: 10, y: 10 }, box, 400, 200, 0, cropRight) === null);

// DPR applied once
const css = { x: 50, y: 30 };
ok('DPR scales a CSS point exactly once', same(toBacking(css, 2), { x: 100, y: 60 }));
ok('DPR of 1 is the identity', same(toBacking(css, 1), css));
ok('a bad DPR is rejected', toBacking(css, 0) === null && toBacking(css, NaN) === null);

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
