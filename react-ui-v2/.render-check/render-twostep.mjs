/**
 * P5D pure checks for the two-step commit reducer and the preview pixel math, through Vite's resolver:
 *
 *   node .render-check/run-module.mjs render-twostep.mjs
 *
 *   * twoStepReducer: arm -> confirm commits only the armed digest, inside the timeout; else IDLE (stale);
 *   * cancel / tick clear an arm; ack and fail only move SUBMITTING;
 *   * the motion governor's decisions, the spring curves against the closed form, the stage panes' requests;
 *   * pixelMath: image<->screen mapping under rotation, fit, crop and DPR (applied once), and rejection outside.
 */
import { twoStepReducer, initialTwoStep, ARM_TIMEOUT_MS, IDLE, ARMED, SUBMITTING, ACK, ERROR } from '../src/engine/twoStep.js';
import { screenToImage, imageToScreen, fitRect, toBacking, frameSize, RAW_WIDTH } from '../src/studio/preview/pixelMath.js';

// The modules below read the browser when they load: give them an empty one.
const none = () => {};
const store = { getItem: () => null, setItem: none, removeItem: none };
const root = { dataset: {}, style: { setProperty: none }, classList: { toggle: none, add: none, remove: none } };
globalThis.localStorage = store;
globalThis.window = { location: { origin: 'http://localhost', hash: '', search: '', protocol: 'http:', host: 'localhost' }, localStorage: store, sessionStorage: store, addEventListener: none, removeEventListener: none, matchMedia: () => ({ matches: false, addEventListener: none, removeEventListener: none }) };
globalThis.document = { documentElement: root, addEventListener: none, removeEventListener: none, querySelector: () => null, hidden: false };
const { governed, busyWith } = await import('../src/fx/motionGovernor.js');
const { springEase } = await import('../src/ui/workstations.js');
const { kindOf, optionsFor } = await import('../src/studio/preview/grid.js');
const { FLICKER_HZ } = await import('../src/studio/preview/prefs.js');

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

const long = run({ type: 'arm', digest: 'a', now: 0, ttl: 60_000 });
ok('an arm with its own time limit keeps it, for the tick and for the confirm',
  twoStepReducer(long, { type: 'tick', now: ARM_TIMEOUT_MS + 1 }).state === ARMED && twoStepReducer(long, { type: 'confirm', digest: 'a', now: 59_999 }).state === SUBMITTING
  && twoStepReducer(long, { type: 'confirm', digest: 'a', now: 60_001 }).state === IDLE);

// checkerboard: every cell centre lands on its own cell, also when the box is fractional and the picture is zoomed
const cells = [];
for (let j = 0; j < 9; j += 1) for (let i = 0; i < 16; i += 1) cells.push([i, j]);
for (const [zoom, left, top] of [[1, 0, 0], [0.33, 10.5, 7.25], [3.7, -913.4, -222.8]]) {
  const b = { left, top, width: 1920 * zoom, height: 1080 * zoom };
  ok(`checkerboard at zoom ${zoom}: every press lands on the cell under it`, cells.every(([i, j]) => {
    const p = screenToImage({ x: left + (i + 0.5) * 120 * zoom, y: top + (j + 0.5) * 120 * zoom }, b, 1920, 1080);
    return p && Math.floor(p.x / 120) === i && Math.floor(p.y / 120) === j;
  }));
}
for (const dpr of [1.25, 1.5, 2.625]) ok(`fractional DPR ${dpr} is applied once`, same(toBacking({ x: 8, y: 16 }, dpr), { x: 8 * dpr, y: 16 * dpr }));

// a raw frame is sent at most RAW_WIDTH wide; what is drawn on it is saved in the pixels of the whole frame
const size = (w, h, media) => { const r = frameSize(w, h, media); return `${r.w}x${r.h}`; };
ok('a reduced 4K frame reports the clip\'s own size', size(RAW_WIDTH, 720, { width: 3840, height: 2160 }) === '3840x2160');
ok('a phone clip stored lying down is measured upright', size(RAW_WIDTH, 2276, { width: 3840, height: 2160 }) === '2160x3840');
ok('odd heights survive the server\'s rounding', size(RAW_WIDTH, 533, { width: 4096, height: 1706 }) === '4096x1706');
ok('a picture that is not reduced keeps its size', size(1920, 1080, { width: 1920, height: 1080 }) === '1920x1080' && size(RAW_WIDTH, 720, { width: 1280, height: 720 }) === '1280x720');
ok('another shape, or no known size, changes nothing', size(RAW_WIDTH, 720, { width: 3840, height: 1600 }) === '1280x720' && size(RAW_WIDTH, 720, {}) === '1280x720');

// ---- the motion governor
const is = (r, mode, why) => r.mode === mode && (why ? new RegExp(why).test(r.why || '') : r.why === null);
ok('idle: what was asked for', is(governed('signature'), 'signature') && is(governed('quiet'), 'quiet') && is(governed('instant'), 'instant'));
ok('reduced motion wins over every mode', is(governed('signature', { reduced: true }), 'instant', 'reduced motion') && is(governed('quiet', { reduced: true, busy: 'x' }), 'instant', 'reduced motion'));
ok('a busy engine turns Signature into Quiet and says why', is(governed('signature', { busy: 'A render is running' }), 'quiet', 'render'));
ok('a busy engine never adds motion to Quiet or Instant', is(governed('quiet', { busy: 'x' }), 'quiet') && is(governed('instant', { busy: 'x' }), 'instant'));
ok('Performance mode is Quiet, with its reason', is(governed('signature', { lite: true }), 'quiet', 'Performance'));
const idle = { processing: false, engineState: 'IDLE', online: true, held: false };
ok('an idle engine holds nothing', busyWith(idle) === null && busyWith({ ...idle, engineState: undefined }) === null);
ok('a render, a compile and a canary count as busy', busyWith({ ...idle, processing: true }) && busyWith({ ...idle, engineState: 'COMPILING_TRT' }) && busyWith({ ...idle, engineState: 'RUNNING_CANARY' }));
ok('an engine that goes silent while busy stays busy', !!busyWith({ ...idle, online: false, processing: true }) && !!busyWith({ ...idle, online: false, held: true }));
ok('an engine that goes silent while idle does not', busyWith({ ...idle, online: false }) === null);

// ---- springs: the shipped curve against m e'' + c e' + k e = 0 solved in closed form
const points = (motion) => { const s = springEase(motion); return { ms: s.ms, at: s.ease.slice(7, -1).split(', ').map(Number) }; };
const [m, k] = [1, 400];
const crit = points([m, k, 2 * Math.sqrt(k * m)]);
const wn = Math.sqrt(k / m);
ok('critically damped: e(t) = (1 + w t) e^(-w t) at every sample', crit.at.slice(1, -1).every((v, i) => {
  const t = ((i + 1) / 20) * (crit.ms / 1000);
  return Math.abs((1 - v) - (1 + wn * t) * Math.exp(-wn * t)) < 2e-3;
}));
ok('critically damped never overshoots', crit.at.every((v) => v <= 1));
ok('every curve starts at 0, ends at 1 and is finite', [[1, 420, 32], [1, 260, 22], [1.4, 300, 34], [1, 100, 60]].every((s) => {
  const p = points(s); return p.at[0] === 0 && p.at.at(-1) === 1 && p.at.every(Number.isFinite) && p.ms > 0;
}));
ok('the Stages grid is the engine\'s own four pictures, with nothing to configure', optionsFor(kindOf('stages'), {}).join() === 'original,swap,restore,final' && kindOf('stages').key === null);
ok('the flicker compare never passes three flashes a second', Math.max(...FLICKER_HZ) <= 3);

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
