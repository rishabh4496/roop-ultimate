// The server-owned lists: what is retried, what a write makes stale, and what this client keeps for itself.
import { MutationObserver, type MutationOptions } from '@tanstack/react-query';
import { answerWith, installBrowser, ok, pretendEngine, stored, tick } from './unit-engine-env';

export default async function () {
  installBrowser();
  const { ApiError, postJSON } = await import('../src/engine/api');
  const { connectInvalidation, createQueryClient, shouldRetry } = await import('../src/state/queryClient');
  const { keys, staleAfter } = await import('../src/state/queries/keys');

  // ── retry: only what may work the next time ──
  const failed = (kind: 'http' | 'network' | 'timeout' | 'parse', status = 0) => new ApiError({ detail: 'x', method: 'GET', path: '/api/x', kind, status });
  ok('no answer is retried', shouldRetry(0, failed('network')));
  ok('a server error is retried', shouldRetry(0, failed('http', 500)) && shouldRetry(1, failed('http', 503)));
  ok('a refusal is not', !shouldRetry(0, failed('http', 404)) && !shouldRetry(0, failed('http', 409)));
  ok('neither is a deadline, an unreadable answer or a bug here', !shouldRetry(0, failed('timeout')) && !shouldRetry(0, failed('parse', 200)) && !shouldRetry(0, new TypeError('x')));
  ok('it gives up', !shouldRetry(2, failed('network')));

  // ── the client's own rules ──
  const client = createQueryClient();
  const defaults = client.getDefaultOptions();
  ok('the browser being offline does not stop a request to this PC', defaults.queries?.networkMode === 'always' && defaults.mutations?.networkMode === 'always');
  ok('a write is never repeated by itself', defaults.mutations?.retry === false);

  // ── a write makes exactly the lists it changes stale ──
  const names = (path: string) => staleAfter(path).map((k) => k.join('/')).sort().join(' ');
  ok('deleting an output', names('/api/output/delete') === keys.outputs.join('/'), names('/api/output/delete'));
  ok('an export writes a new output', names('/api/export/apply') === keys.outputs.join('/'));
  const facesetLists = [keys.facesets, keys.morph].map((k) => k.join('/')).sort().join(' ');
  ok('every faceset write, and the blend list drawn from the library', ['/api/faceset/library/rename', '/api/facemgr/morph/save', '/api/identity/export_fsz'].every((p) => names(p) === facesetLists));
  ok('loading a faceset changes the cast and the blend list, not the library', names('/api/faceset/library/load') === keys.morph.join('/'));
  ok('a joined split', names('/api/queue/segments/join').includes(keys.segments.join('/')) && names('/api/queue/segments/join').includes(keys.outputs.join('/')));
  ok('a project write', names('/api/projects/ab-1/discard').includes(keys.projects.join('/')));
  ok('a faceset built from faces lands in the outputs', names('/api/facemgr/build') === keys.outputs.join('/'));
  ok('settings change what the engine reports about itself', names('/api/settings').includes(keys.meta.join('/')) && names('/api/autotune/revert').includes(keys.meta.join('/')));
  ok('a cleared cache', names('/api/trt_cache/clear') === keys.trtCache.join('/'));
  ok('a preview changes nothing', names('/api/preview') === '');
  ok('the storage scan takes minutes, so no write starts one', !['/api/storage/delete', '/api/output/delete', '/api/trt_cache/clear'].some((p) => names(p).includes(keys.storage.join('/'))));

  const engine = pretendEngine((path) => (path === '/api/output/delete' ? { status: 'success' } : path === '/api/reveal' ? { httpStatus: 404, message: 'file not found' } : {}));
  const off = connectInvalidation(client);
  client.setQueryData(keys.outputs, { output_path: null, files: [] });
  client.setQueryData(keys.facesets, { entries: [], dir: '' });
  await postJSON('/api/output/delete', { name: 'a.mp4' });
  ok('a finished write marks its list', client.getQueryState(keys.outputs)?.isInvalidated === true);
  ok('and leaves the others', client.getQueryState(keys.facesets)?.isInvalidated === false);
  client.setQueryData(keys.outputs, { output_path: null, files: [] });
  await postJSON('/api/reveal', { path: 'x' }).catch(() => {});
  ok('a refused write marks nothing', client.getQueryState(keys.outputs)?.isInvalidated === false);
  off();
  await postJSON('/api/output/delete', { name: 'a.mp4' });
  ok('nothing is marked after disconnecting', client.getQueryState(keys.outputs)?.isInvalidated === false && engine.requests.length === 3);
  client.clear();

  // ── the reads ask for exactly what app/routes_*.py serves ──
  const { queries } = await import('../src/state/queries');
  const asked: string[] = [];
  engine.answer = (_path, _body, url) => { asked.push(url); return {}; };
  const reader = createQueryClient();
  const read = async (q: { queryKey: readonly unknown[]; queryFn?: unknown }) => { await reader.fetchQuery(q as never); return asked[asked.length - 1]; };
  ok('tracks name the clip and the threshold', await read(queries.timelineTracks('m 1', 0.65)) === '/api/target/timeline_tracks?media_id=m%201&threshold=0.65');
  ok('tracks without a threshold', await read(queries.timelineTracks('m1')) === '/api/target/timeline_tracks?media_id=m1');
  ok('hardware', await read(queries.hardware()) === '/api/system/hardware');
  ok('update check reads the record', await read(queries.updateCheck()) === '/api/update/check');
  ok('a review', await read(queries.review('r1')) === '/api/reviews?id=r1');
  ok('a project', await read(queries.project('p/1')) === '/api/projects/p%2F1');
  reader.clear();

  ok('the review of one frame', await read(queries.reviewFaces('r1', 12)) === '/api/reviews/faces?id=r1&frame=12');
  ok('past benchmark runs', await read(queries.benchmarkProfiles()) === '/api/benchmark/profiles?limit=20');

  // ── the writes, and what each one does to this client besides marking lists ──
  const { writes } = await import('../src/state/queries');
  const { useStudio } = await import('../src/engine/studio');
  const cache = createQueryClient();
  const write = <V, R>(options: MutationOptions<R, Error, V>, body: V) => new MutationObserver(cache, options).mutate(body);
  const paths = () => engine.requests.map((r) => r.path);
  const inventory = { items: [], categories: [] };
  engine.answer = (path) => (path === '/api/storage/delete' ? { deleted: {}, inventory } : path === '/api/trt_cache/clear' ? { status: 'cleared', after: { total_mb: 7 } } : {});
  engine.requests.length = 0;
  await write(writes.deleteStorageItem, 'x1');
  ok('a storage delete shows its own answer, no second scan', cache.getQueryData(keys.storage) !== undefined && paths().join() === '/api/storage/delete' && engine.requests[0]?.body.confirm === true, paths());
  await write(writes.clearTrtCache, 'stale');
  ok('so does clearing the TensorRT cache', (cache.getQueryData(keys.trtCache) as { total_mb: number }).total_mb === 7);

  engine.answer = (path) => (path === '/api/meta' ? { swap_models: ['b'] } : path === '/api/settings' ? { swap_model: 'b' } : path === '/api/state' ? {}
    : path.endsWith('/load') ? { project: {}, clip_fx: { markers: [3] } } : {});
  engine.requests.length = 0;
  useStudio.getState().setSettings({ swap_model: 'edited' });
  await write(writes.project, { id: 'p/1', action: 'load' });
  const order = paths();
  ok('an edit still waiting is sent before the project replaces it', order[0] === '/api/settings' && order[1] === '/api/projects/p%2F1/load', order);
  ok('then everything is read again', order.slice(2).includes('/api/meta') && order.slice(2).includes('/api/state') && useStudio.getState().settings?.swap_model === 'b', order);
  ok('and the clip tools come back', Object.values(useStudio.getState().clipFx).some((fx) => fx.markers?.length === 1), useStudio.getState().clipFx);

  engine.requests.length = 0;
  await write(writes.project, { id: 'p1', action: 'validate' });
  ok('a check changes nothing here', paths().join() === '/api/projects/p1/validate', paths());
  stored.setItem('roop.v3.authorized', '["scope"]');
  await write(writes.project, { id: 'p1', action: 'consent/revoke' });
  ok('a withdrawn permission is asked for again', stored.getItem('roop.v3.authorized') === '[]');

  engine.requests.length = 0;
  await write(writes.applyBenchmark, { run_id: 'r', recommended_settings: {} });
  ok('tuned settings are read back', paths().includes('/api/settings') && paths()[0] === '/api/benchmark/apply', paths());
  engine.requests.length = 0;
  await write(writes.rerenderSegment, { id: 'j1', start: true, consent_attested: true });
  ok('a slice is rendered again with the permission the engine asks for', engine.requests[0]?.body.consent_attested === true && engine.requests[0]?.body.start === true);
  // a benchmark or an auto-tune ends by itself, between two reads
  cache.setQueryData(keys.benchmarkProgress, { running: true });
  cache.setQueryData(keys.benchmarkResult, { ready: false, running: true, error: '' });
  engine.answer = () => ({ running: false });
  await cache.fetchQuery(queries.benchmarkProgress());
  ok('the report is read when the benchmark ends', cache.getQueryState(keys.benchmarkResult)?.isInvalidated === true);
  cache.setQueryData(keys.autotune, { ready: false, result: null });
  engine.requests.length = 0;
  engine.answer = (path) => (path === '/api/autotune' ? { ready: true, result: { finished: 'now', applied: { provider: 'tensorrt' } } } : {});
  await cache.fetchQuery(queries.autotune());
  ok('and the settings when auto-tune wrote its winner', paths().includes('/api/settings'), paths());
  engine.requests.length = 0;
  await cache.fetchQuery(queries.autotune());
  ok('once', paths().join() === '/api/autotune', paths());
  cache.clear();

  // ── a run that has started, or has ended, is known to the per-frame code without a React render ──
  const { useRun } = await import('../src/engine/run');
  const { transientStore } = await import('../src/state/transientStore');
  const was = useRun.getState().progress;
  useRun.setState({ progress: { ...was, processing: true } });
  ok('a render is active', transientStore.getState().renderActive);
  useRun.setState({ progress: { ...was, processing: false } });
  ok('and then it is not', !transientStore.getState().renderActive);

  // ── the end of a render writes files nobody posted for ──
  const watching = createQueryClient();
  const stop = connectInvalidation(watching);
  watching.setQueryData(keys.outputs, { output_path: null, files: [] });
  watching.setQueryData(keys.storage, { items: [] });
  useRun.setState({ progress: { ...was, processing: true } });
  ok('nothing is new when it starts', watching.getQueryState(keys.outputs)?.isInvalidated === false);
  useRun.setState({ progress: { ...was, processing: false } });
  ok('the outputs are read again when it ends', watching.getQueryState(keys.outputs)?.isInvalidated === true);
  ok('and the storage scan is not', watching.getQueryState(keys.storage)?.isInvalidated === false);
  stop();
  watching.clear();

  // ── this client's own preferences ──
  stored.clear();
  stored.setItem('roop.v3.studio', JSON.stringify({ state: { panes: { left: 9999, right: 'x' }, folds: { a: true, b: 3 }, section: 'masking', recentTargets: ['C:/a.mp4', 5] }, version: 1 }));
  const { useStudioPrefs, PANE_LIMITS } = await import('../src/state/studioPrefs');
  await useStudioPrefs.persist.rehydrate();    // another check may have loaded the module already
  const prefs = useStudioPrefs.getState();
  ok('a hand-edited file cannot break the layout', prefs.panes.left === PANE_LIMITS.left.max && prefs.panes.right === PANE_LIMITS.right.start, prefs.panes);
  ok('wrong types are dropped', prefs.folds.a === true && !('b' in prefs.folds) && prefs.recentTargets.join() === 'C:/a.mp4');
  prefs.setPane('left', -5);
  prefs.setFold('grade', true);
  for (let i = 0; i < 12; i += 1) prefs.addRecentTarget(`C:/${i}.mp4`);
  prefs.addRecentTarget('C:/11.mp4');
  const now = useStudioPrefs.getState();
  ok('a pane stays usable', now.panes.left === PANE_LIMITS.left.min);
  ok('recent targets: newest first, once each, bounded', now.recentTargets.length === 8 && now.recentTargets[0] === 'C:/11.mp4' && new Set(now.recentTargets).size === 8);
  ok('it is written down', String(stored.getItem('roop.v3.studio')).includes('C:/11.mp4'));

  // ── the faceset library, through the same cache ──
  const { libraryActions } = await import('../src/engine/useLibrary');
  const entry = { filename: 'a.fsz3d', name: 'a', path: 'C:/f/a.fsz3d', size: 1, mtime: 1, faces: 3, thumb: '' };
  const shared = createQueryClient();
  engine.requests.length = 0;
  engine.answer = (path) => (path.endsWith('/delete') ? { entries: [entry], dir: 'C:/f' } : { entries: [], dir: 'C:/f' });
  const library = libraryActions(shared);
  ok('a delete that left the file there is not called a success', await library.remove(entry, true) === false);
  ok('the answer is the new list', (shared.getQueryData(keys.facesets) as { entries: unknown[] }).entries.length === 1);
  engine.answer = () => ({ entries: [], dir: 'C:/f' });
  ok('a delete that worked', await library.remove(entry, true) === true && (shared.getQueryData(keys.facesets) as { entries: unknown[] }).entries.length === 0);
  shared.clear();
  answerWith(() => false)();
  await tick();
}
