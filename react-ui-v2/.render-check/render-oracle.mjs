/**
 * P5F: the V5 playbook's independent UI oracle, run against the code the app really uses:
 *
 *   node .render-check/run-module.mjs render-oracle.mjs
 *
 * The expected numbers are the oracle's own (worked out from the definitions, not from this code). Points are continuous edge
 * coordinates: a W x H picture spans [0,W] x [0,H] and pixel i has its centre at i + 0.5.
 */
globalThis.window ??= { location: { origin: 'http://localhost', host: 'localhost' }, matchMedia: () => ({ matches: false, addEventListener() {} }) };
globalThis.localStorage ??= { getItem: () => null, setItem() {}, removeItem() {} };
globalThis.document ??= { documentElement: { dataset: {}, style: { setProperty() {} }, classList: { add() {}, remove() {} }, offsetWidth: 0 } };
const { fitRect, imageToScreen, screenToImage, toBacking } = await import('../src/studio/preview/pixelMath.js');
const { acceptSnapshot } = await import('../src/engine/transactions.js');
const { frameRatio } = await import('../src/screens/observatory.js');
const { inOutOf } = await import('../src/engine/payload.js');
const { WORKSTATIONS } = await import('../src/ui/workstations.js');

let failures = 0;
const ok = (name, cond, got) => {
  if (cond) { console.log(`  PASS  ${name}`); return; }
  failures += 1;
  console.log(`  FAIL  ${name}${got === undefined ? '' : `  got ${JSON.stringify(got)}`}`);
};
const near = (p, x, y) => !!p && Math.abs(p.x - x) < 1e-9 && Math.abs(p.y - y) < 1e-9;

// A clockwise quarter turn: (x, y) -> (H - y, x).
const turned = fitRect(100, 50, 90, 50, 100);
ok('a turned 100 x 50 picture fills a 50 x 100 box', turned.width === 50 && turned.height === 100 && turned.left === 0 && turned.top === 0, turned);
ok('the first pixel centre lands at the top right', near(imageToScreen({ x: 0.5, y: 0.5 }, turned, 100, 50, 90), 49.5, 0.5));
ok('a point turns and comes back', near(screenToImage(imageToScreen({ x: 27.5, y: 40.5 }, turned, 100, 50, 90), turned, 100, 50, 90), 27.5, 40.5));
for (const rot of [0, 90, 180, 270]) {
  const crop = { x: 0.1, y: 0.2, w: 0.5, h: 0.4 };
  const box = fitRect(1920, 1080, rot, 777, 431);
  const s = screenToImage({ x: box.left + box.width * 0.31, y: box.top + box.height * 0.77 }, box, 1920, 1080, rot, crop);
  ok(`${rot} degrees, zoomed and off centre: screen -> picture -> screen`, near(imageToScreen(s, box, 1920, 1080, rot, crop), box.left + box.width * 0.31, box.top + box.height * 0.77));
}

// Fit, letterbox and a fractional screen scale.
const box = fitRect(1920, 1080, 0, 800, 600);
const css = imageToScreen({ x: 127.5, y: 52.5 }, box, 1920, 1080);
ok('fit to the box and back', near(screenToImage(css, box, 1920, 1080), 127.5, 52.5));
ok('the screen scale is applied once, to the backing store only', Math.abs(toBacking(css, 1.25).x / 1.25 - css.x) < 1e-9 && near(screenToImage(css, box, 1920, 1080), 127.5, 52.5));
ok('a click on the black bar selects nothing', screenToImage({ x: 400, y: 1 }, box, 1920, 1080) === null);

// In and Out are 1-based and inclusive.
const count = (t) => { const { a, b } = inOutOf(t); return b - a + 1; };
ok('frames 2 to 31 are 30 frames', count({ frames: 90, start_frame: 2, end_frame: 31 }) === 30);
ok('one frame is one frame', count({ frames: 90, start_frame: 1, end_frame: 1 }) === 1);

// Progress: unknown is unknown, and a full count is a full count, not a finished file.
for (const [done, total] of [[0, 0], [11, 10], [NaN, 100], [true, 1]]) ok(`progress ${done}/${total} is unknown`, frameRatio({ done, total }) === null);
ok('progress 5/10 and 10/10', frameRatio({ done: 5, total: 10 }) === 0.5 && frameRatio({ done: 10, total: 10 }) === 1);

// Full snapshots: gaps are fine, going back is not. The app keeps a history of engine runs instead of a job id, because the
// engine numbers every status in one sequence per process.
const older = acceptSnapshot(null, { seq: 900, generation: 1 });
const cur = acceptSnapshot(older, { seq: 7, generation: 2 });
ok('a later snapshot is taken across a gap', !!acceptSnapshot(cur, { seq: 9, generation: 2 }));
ok('the same or an earlier one is dropped', !acceptSnapshot(cur, { seq: 7, generation: 2 }) && !acceptSnapshot(cur, { seq: 6, generation: 2 }));
ok('a replaced engine run is dropped however high its number', !acceptSnapshot(cur, { seq: 901, generation: 1 }));

// Springs: m e'' + c e' + k e = 0 settles only when m, k > 0 and c > 0; critical damping never overshoots.
const w = Math.sqrt(400);
const e = (t) => (1 + w * t) * Math.exp(-w * t);
ok('critical damping decays without passing zero', e(0) === 1 && e(0.01) > e(0.05) && e(0.05) > e(0.2) && e(1) < 1e-6);
const springs = WORKSTATIONS.filter((s) => Array.isArray(s.motion));
ok('every style spring settles', springs.length > 0 && springs.every(({ motion: [m, k, c] }) => m > 0 && k > 0 && c > 0), springs.map((s) => s.motion));
ok('no style spring swings back and forth visibly (damping ratio at least 0.5)', springs.every(({ motion: [m, k, c] }) => c / (2 * Math.sqrt(k * m)) >= 0.5),
  springs.map((s) => [s.id, s.motion[2] / (2 * Math.sqrt(s.motion[1] * s.motion[0]))]));

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
