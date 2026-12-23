/**
 * P5A pure transaction rules, plain node through Vite's resolver:
 *
 *   node .render-check/run-module.mjs render-transactions.mjs
 *
 *   * jobPhase: every backend state maps, COMPLETED stays "completed_unverified", unknown is null;
 *   * acceptSnapshot: only a newer snapshot of the same generation is accepted;
 *   * previewIsCurrent: a changed target, frame, selection or generation drops the response.
 */
import { jobPhase, acceptSnapshot, previewKey, previewIsCurrent } from '../src/engine/transactions.js';

let failures = 0;
const ok = (name, cond) => {
  if (cond) { console.log(`  PASS  ${name}`); return; }
  failures += 1;
  console.log(`  FAIL  ${name}`);
};

ok('PROCESSING is executing', jobPhase('PROCESSING') === 'executing');
ok('COMPLETED is never claimed verified', jobPhase('COMPLETED') === 'completed_unverified');
ok('RECOVERABLE waits in the queue', jobPhase('RECOVERABLE') === 'queued');
ok('an unknown state is null, not "complete"', jobPhase('DONE') === null && jobPhase(undefined) === null);

ok('the first snapshot is accepted', acceptSnapshot(null, { seq: 1, generation: 'a' }));
ok('a newer snapshot of the same generation is accepted', acceptSnapshot({ seq: 1, generation: 'a' }, { seq: 2, generation: 'a' }));
ok('a stale or repeated snapshot is dropped', !acceptSnapshot({ seq: 2, generation: 'a' }, { seq: 2, generation: 'a' }) && !acceptSnapshot({ seq: 2, generation: 'a' }, { seq: 1, generation: 'a' }));
const restarted = acceptSnapshot({ seq: 900, generation: 'a' }, { seq: 1, generation: 'b' });
ok('a restarted engine is followed, although its count starts again', restarted?.generation === 'b' && restarted.seq === 1);
ok('a late answer from before the restart is dropped', !acceptSnapshot(restarted, { seq: 901, generation: 'a' }));
const again = acceptSnapshot(restarted, { seq: 1, generation: 'c' });
ok('after two restarts, a late answer from the first process is still dropped', again?.generation === 'c' && !acceptSnapshot(again, { seq: 902, generation: 'a' }));
ok('a snapshot without an integer seq is dropped', !acceptSnapshot(null, { generation: 'a' }) && !acceptSnapshot(null, null));

const base = { targetMediaId: 't1', frame: 12, selectionVersion: 3, previewRevision: 7 };
const asked = previewKey(base);
ok('an unchanged state keeps the preview current', previewIsCurrent(asked, previewKey({ ...base })));
for (const [field, patch] of [['target', { targetMediaId: 't2' }], ['frame', { frame: 13 }], ['selection', { selectionVersion: 4 }], ['generation', { previewRevision: 8 }]]) {
  ok(`a changed ${field} drops the preview`, !previewIsCurrent(asked, previewKey({ ...base, ...patch })));
}

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
