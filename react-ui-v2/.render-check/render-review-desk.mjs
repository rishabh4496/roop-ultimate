/**
 * P5E review desk pure rules, plain node through Vite's resolver:
 *
 *   node .render-check/run-module.mjs render-review-desk.mjs
 *
 *   * a failed finalize, a frame-count mismatch, orphans, lost colour and zero verified faces each yield one item;
 *   * a run with no finalize report is counted as unverified, never as clean;
 *   * items are deduped and ordered newest first, then most severe first;
 *   * frames are always null (no endpoint reports them).
 */
import { deriveReviewItems } from '../src/screens/reviewDesk.js';

let failures = 0;
const ok = (name, cond) => {
  if (cond) { console.log(`  PASS  ${name}`); return; }
  failures += 1;
  console.log(`  FAIL  ${name}`);
};

const clean = { ok: true, state: 'DONE', frames: 10, expected_frames: 10, problems: [], orphans: [], color_preserved: true, output: 'C:\\out\\a.mp4' };
const bad = { ok: false, state: 'FAILED', frames: 8, expected_frames: 10, problems: ['short write'], orphans: ['x.part'], color_preserved: false, output: 'b.mp4' };
const run = (time, s4, s2) => ({ time, outputs: ['z.mp4'], report: { stages: { STAGE_4_FINALIZE: s4, ...(s2 ? { STAGE_2_ACTIVE_PREPASS: s2 } : {}) } } });

const clean1 = deriveReviewItems([run(100, clean, { verified_target_frames: 5 })]);
ok('a clean finalize yields no items', clean1.items.length === 0 && clean1.verifiedRuns === 1);

const r = deriveReviewItems([run(200, bad, { verified_target_frames: 0 })]);
const reasons = r.items.map((i) => i.reason).sort();
ok('a bad finalize yields failure, frame mismatch, orphans, colour and no-face items',
  JSON.stringify(reasons) === JSON.stringify(['COLOR_NOT_PRESERVED', 'FINALIZE_FAILED', 'FRAME_COUNT_MISMATCH', 'NO_VERIFIED_FACES', 'ORPHAN_SEGMENTS']));
ok('the output name comes from the finalize record', r.items.every((i) => i.output === 'b.mp4'));
ok('frame is always unknown (null)', r.items.every((i) => i.frame === null));
ok('the finalize detail carries the engine problem text', r.items.find((i) => i.reason === 'FINALIZE_FAILED').detail === 'short write');

const missing = deriveReviewItems([{ time: 50, outputs: ['old.mp4'] }, run(60, clean, null)]);
ok('a run without a finalize report is unverified, not clean', missing.unverifiedRuns === 1 && missing.verifiedRuns === 1 && missing.items.length === 0);

const dup = deriveReviewItems([run(300, bad, null), run(300, bad, null)]);
ok('identical runs are deduped', dup.items.filter((i) => i.reason === 'FINALIZE_FAILED').length === 1);

const order = deriveReviewItems([
  run(100, { ...clean, orphans: ['o'] }, null),
  run(300, bad, null),
]);
ok('newest first', order.items[0].time === 300 && order.items[order.items.length - 1].time === 100);
const same = deriveReviewItems([run(400, { ...clean, problems: ['minor'] }, null), run(400, { ...clean, color_preserved: false }, null)]);
ok('same time: higher severity first', same.items[0].severity === 'medium' && same.items[1].severity === 'low');

const none = deriveReviewItems(undefined);
ok('missing entries give an empty, honest result', none.runs === 0 && none.items.length === 0);
const junk = deriveReviewItems([null, 'x', 3, { time: 1 }]);
ok('malformed rows are skipped without throwing', junk.runs === 1 && junk.unverifiedRuns === 1 && junk.items.length === 0);

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
