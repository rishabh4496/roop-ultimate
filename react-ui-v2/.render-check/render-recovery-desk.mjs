/**
 * RecoveryDesk data mapping, plain node through Vite's resolver:
 *
 *   node .render-check/run-module.mjs render-recovery-desk.mjs
 *
 *   * only RECOVERABLE, INTERRUPTED and PAUSED rows are kept;
 *   * a missing or non-array reply yields no rows (no throw);
 *   * the rows keep every field the component reads, as checkpoints.summarize writes them.
 */
// The engine client reads window.location.origin at import time; this pure mapping needs nothing else.
globalThis.window ??= { location: { origin: 'http://localhost' } };
const { unfinishedRows } = await import('../src/screens/RecoveryDesk.jsx');

let failures = 0;
const ok = (name, cond) => {
  if (cond) { console.log(`  PASS  ${name}`); return; }
  failures += 1;
  console.log(`  FAIL  ${name}`);
};

// Shape of checkpoints.summarize (app/project_checkpoint.py), one row per state.
const row = (id, state, extra = {}) => ({
  id, job_id: 'j', name: `${id}.mp4`, state, updated_at: 1700000000.5, safe_frame: 10, next_frame: 11,
  segments: 2, recoverable: state === 'RECOVERABLE', validation_errors: [], error: '', project_file: `${id}.roop`,
  ...extra,
});
const payload = { projects: [
  row('a', 'RECOVERABLE'), row('b', 'INTERRUPTED'), row('c', 'PAUSED'),
  row('d', 'COMPLETED'), row('e', 'FAILED'), row('f', 'PROCESSING'),
] };

const kept = unfinishedRows(payload).map((p) => p.id);
ok('keeps only RECOVERABLE, INTERRUPTED and PAUSED rows', JSON.stringify(kept) === JSON.stringify(['a', 'b', 'c']));
ok('missing projects key yields no rows', unfinishedRows({}).length === 0);
ok('null reply yields no rows', unfinishedRows(null).length === 0);
ok('non-array projects yields no rows', unfinishedRows({ projects: 'x' }).length === 0);

const first = unfinishedRows(payload)[0];
const fields = ['id', 'name', 'state', 'recoverable', 'safe_frame', 'updated_at', 'validation_errors', 'error'];
ok('rows carry every field the component reads', fields.every((k) => k in first));
ok('updated_at stays a number (ago() takes epoch seconds)', typeof first.updated_at === 'number');
ok('validation_errors stays an array', Array.isArray(first.validation_errors));

globalThis.__RENDER_CHECK_FAILURES__ = failures;
console.log(failures === 0 ? 'render-recovery-desk: all checks passed' : `render-recovery-desk: ${failures} failed`);
