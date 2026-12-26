// Which answers still count: job phases, snapshots, preview keys.
import { ok } from './unit-engine-env';

export default async function () {
  const { jobPhase, acceptSnapshot, previewKey, previewIsCurrent } = await import('../src/engine/transactions');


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
}
