/**
 * P5E review desk pure rules, plain node through Vite's resolver:
 *
 *   node .render-check/run-module.mjs render-review-desk.mjs
 *
 *   * a failed finalize, a frame-count mismatch, orphans, lost colour and zero verified faces each yield one item;
 *   * a run with no finalize report is counted as unverified, never as clean;
 *   * items are deduped and ordered newest first, then most severe first;
 *   * a file finding has no frame; the frame ranges come from the engine's last-render report;
 *   * a saved report holds no folder and no file name.
 */
import { deriveReviewItems, reviewReceipt, targetFor, videosToReview } from '../src/screens/reviewDesk.js';
import { redact } from '../src/screens/redact.js';
import { matchesText } from '../src/fx/termModel.js';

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

const videos = videosToReview({ videos: [{ video: 'ana.mp4', frames: 90, outcome: { swapped: 80 }, exceptions: [{ status: 'OCCLUSION', reason: 'covered', track: 2, frames: 10, ranges: [[11, 20], ['x', 2]] }] }] });
ok('ranges are kept as sent, malformed ones dropped', JSON.stringify(videos[0].exceptions[0].ranges) === '[[11,20]]');
ok('no report gives nothing to review', videosToReview(null).length === 0 && videosToReview({ videos: 'x' }).length === 0);
ok('a clip is matched only when its name is unique', targetFor('a', [{ name: 'b' }, { name: 'a' }]) === 1 && targetFor('a', [{ name: 'a' }, { name: 'a' }]) === -1);

for (const [text, want] of [
  ['open C:\\Users\\ana\\my clips\\holiday one.mp4 failed', 'open <path> failed'],
  ['saved G:/out/x.mp4', 'saved <path>'],
  ['read \\\\nas\\share\\x.png ok', 'read <path> ok'],
  ['from "/home/ana/x.mov"', 'from "<path>"'],
  ['Processing ana_smith.mp4 took 3 secs', 'Processing <file>.mp4 took 3 secs'],
  ['token=abc123 sent', 'token=<hidden> sent'],
  ['HF_TOKEN=hf_abc loaded', 'HF_TOKEN=<hidden> loaded'],
  ['Authorization: Bearer eyJh.abc', 'Authorization: <hidden>'],
  ['saved C:\\Users\\ana\\Holiday Trip', 'saved <path>'],
  ['from /home/ana/my clips/x.mov done', 'from <path> done'],
  ['saved ana_report.json', 'saved <file>.json'],
  ['GPU 41% · 38.2 fps · frame 12/90', 'GPU 41% · 38.2 fps · frame 12/90'],
  ['ratio 3/4 on S3: ok', 'ratio 3/4 on S3: ok'],
]) ok(`redact: ${text}`, redact(text) === want || (console.log(`          got ${redact(text)}`), false));

ok('a known name with spaces goes whole', redact('Processing ana smith.mp4 took 3 secs', ['ana smith.mp4']) === 'Processing <file> took 3 secs');
const receipt = JSON.stringify(reviewReceipt({ review: deriveReviewItems([run(200, { ...bad, problems: ['short write to C:\\out\\ana.mp4'] }, null)]), videos, settings: { swap_model: 'inswapper', output_path: 'C:\\secret' },
  engines: { swap_engines: [{ name: 'inswapper', files: [{ file: 'inswapper_128.onnx', sha256: 'f'.repeat(64), rights: 'OWNER_LOCAL', state: 'ready' }] }] }, created: 'now' }));
ok('the saved report has no clip name, folder or other setting', !/ana|secret|out\\/.test(receipt));
ok('it has the model hash, the ranges and no identity claim', receipt.includes('f'.repeat(64)) && receipt.includes('[11,20]') && receipt.includes('"identity_verified":false'));
ok('log search needs every word', matchesText({ src: 'gpu', msg: 'Swap started' }, 'swap gpu') && !matchesText({ src: 'gpu', msg: 'Swap started' }, 'swap cpu') && matchesText({ src: '', msg: 'x' }, ''));

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
