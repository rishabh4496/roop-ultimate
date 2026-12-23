/**
 * Late, repeated and failed answers against the real Studio and run stores (P5A), plain node:
 *
 *   node .render-check/run-module.mjs render-state-races.mjs
 */
let failures = 0;
const ok = (name, condition, detail = '') => {
  if (condition) { console.log(`  PASS  ${name}`); return; }
  failures += 1;
  console.log(`  FAIL  ${name}${detail === '' ? '' : `\n          ${detail}`}`);
};
const tick = (ms = 0) => new Promise((r) => { setTimeout(r, ms); });

const stored = { roop_v2_clipfx: JSON.stringify({ good: { roto: [{ id: 1 }], curves: { blend: [] } }, bad: 'text', worse: { roto: 5, pins: null, curves: [], audio: 3 } }) };
globalThis.localStorage = { getItem: (k) => stored[k] ?? null, setItem: (k, v) => { stored[k] = v; }, removeItem: (k) => { delete stored[k]; } };
globalThis.window = { location: { origin: 'http://127.0.0.1', host: '127.0.0.1' } };

const requests = [];
let answer = () => ({});
globalThis.fetch = async (url, init) => {
  const path = new URL(url).pathname;
  const body = init?.body ? JSON.parse(init.body) : {};
  requests.push({ path, body });
  const data = await answer(path, body);
  const status = data?.httpStatus || 200;
  return new Response(JSON.stringify(data), { status, headers: { 'content-type': 'application/json' } });
};
const sent = (path) => requests.filter((r) => r.path === path);

const { answerWith } = await import('./answer.mjs');
answerWith(() => true);
const { useStudio } = await import('../src/engine/studio.js');
const { useRun } = await import('../src/engine/run.js');
const { useToasts } = await import('../src/ui/controls.jsx');
const { clipFxOf } = await import('../src/engine/payload.js');
const toasts = () => useToasts.getState().toasts.map((t) => t.message).join(' | ');

console.log('── saved tool state ────────────────────────────────────────');
ok('a good clip entry survives', clipFxOf({ clipFx: useStudio.getState().clipFx, targetMediaId: 'good' }).roto.length === 1);
ok('damaged entries become empty tools', ['bad', 'worse'].every((id) => {
  const fx = clipFxOf({ clipFx: useStudio.getState().clipFx, targetMediaId: id });
  return ['roto', 'pins', 'overrides', 'markers'].every((k) => Array.isArray(fx[k])) && !Array.isArray(fx.curves) && typeof fx.curves === 'object';
}));

const clips = [{ media_id: 'A', name: 'a.mp4', frames: 90 }, { media_id: 'B', name: 'b.mp4', frames: 90 }, { media_id: 'C', name: 'c.mp4', frames: 90 }];
const context = (id) => ({ target_media_id: id, target_person_ids: [`person-${id}`], target_faces: [`face-${id}`], target_groups: [0], target_person_source_mapping: {} });
const reset = () => {
  requests.length = 0;
  answer = () => ({});
  useToasts.setState({ toasts: [] });
  useRun.setState({ busy: '', progress: { ...useRun.getState().progress, processing: false } });
  useStudio.setState({
    settings: { face_detection_mode: 'All faces', selected_enhancer: 'None', swap_model: 'inswapper', max_face_distance: 0.65, blend_ratio: 0.8 },
    sources: ['data:a'], sourcesInfo: [{ id: 's1', name: 'One' }], selectedSource: 0,
    targets: clips, selectedTarget: 0, targetMediaId: 'A', targetPersonIds: ['person-A'], targetFaces: ['face-A'], targetGroups: [0],
    faceMapping: {}, frame: 1, previewMode: 'original', diagView: 'none', selectedTargetPersonId: null, selTargetFace: 0,
  });
};

console.log('── switching clips ─────────────────────────────────────────');
{
  reset();
  const hold = {};
  answer = (path, body) => new Promise((resolve) => { hold[body.target_media_id] = () => resolve({ targets: clips, selected_target_index: body.index, ...context(body.target_media_id) }); });
  const first = useStudio.getState().selectTarget(1);
  await tick(5);
  const skipped = useStudio.getState().selectTarget(0);
  const last = useStudio.getState().selectTarget(2);
  await tick(5);
  hold.C?.(); hold.B(); await tick(5); hold.C();
  await Promise.all([first, skipped, last]);
  const s = useStudio.getState();
  ok('the last clip chosen wins when the first answer is late', s.selectedTarget === 2 && s.targetMediaId === 'C' && s.targetPersonIds[0] === 'person-C', `${s.selectedTarget} ${s.targetMediaId}`);
  ok('the engine is told about the last clip last, and not about one clicked past', sent('/api/target/select').map((r) => r.body.target_media_id).join('') === 'BC');
}
for (const [name, act] of [
  ['auto-capture', (s) => s.autoCapture()], ['face bank', (s) => s.faceBank()], ['auto-group', (s) => s.autoGroup()],
  ['find angles', (s) => s.findAngles({ id: 'person-A', name: 'A', rank: 0 })], ['add angle', (s) => s.addAngle({ id: 'person-A', name: 'A', rank: 0 })],
  ['capture face', (s) => s.captureFace({ faceIndex: 0 })], ['rename', (s) => s.renamePerson({ id: 'person-A' }, 'x')],
  ['remove person', (s) => s.removePerson({ id: 'person-A', name: 'A', faceIndices: [0] })], ['clear people', (s) => s.clearPeople()],
]) {
  reset();
  let release;
  answer = (path) => (path === '/api/target/select' ? { targets: clips, selected_target_index: 1, ...context('B') }
    : path === '/api/settings' ? {} : new Promise((resolve) => { release = () => resolve({ ...context('A'), count: 1 }); }));
  const running = act(useStudio.getState());
  await tick();
  await useStudio.getState().selectTarget(1);
  const mode = useStudio.getState().settings.face_detection_mode;
  release();
  await running;
  const s = useStudio.getState();
  ok(`${name}: a late answer for the clip that was left changes nothing`, s.targetMediaId === 'B' && s.targetPersonIds[0] === 'person-B' && s.targetFaces[0] === 'face-B' && s.settings.face_detection_mode === mode,
    `${s.targetMediaId} ${s.targetPersonIds} ${s.settings.face_detection_mode}`);
}

console.log('── preview ─────────────────────────────────────────────────');
{
  reset();
  const held = [];
  answer = (path) => (path === '/api/preview' ? new Promise((resolve) => { held.push(resolve); }) : {});
  const asked = useStudio.getState().requestPreview();
  await tick(5);
  useStudio.setState({ sourcesInfo: [{ id: 's2', name: 'Two' }] });       // same count and index, another face
  held[0]({ image: 'old' });
  await tick(5);
  ok('a picture made with another source is not shown', useStudio.getState().preview.image !== 'old');
  ok('and a fresh one is asked for', held.length === 2);
  held[1]?.({ image: 'new' });
  await asked;
  await tick(5);
  ok('which is shown', useStudio.getState().preview.image === 'new' && !useStudio.getState().preview.loading);
}

console.log('── start ───────────────────────────────────────────────────');
const engine = (extra = {}) => (path, body) => (extra[path] ? extra[path](body) : path === '/api/queue' ? { jobs: [], running: false } : path === '/api/swap' ? { status: 'started' } : {});
{
  reset();
  answer = engine();
  useStudio.getState().setSetting('blend_ratio', 0.4);
  ok('Start works', await useRun.getState().start() === true);
  const order = requests.map((r) => r.path);
  ok('settings are saved before the render starts', order.indexOf('/api/settings') >= 0 && order.indexOf('/api/settings') < order.indexOf('/api/swap'), order.join(' '));
  ok('the render carries a command id', typeof sent('/api/swap')[0].body.command_id === 'string');
}
{
  reset();
  let refuse = true;
  answer = engine({ '/api/settings': () => (refuse ? { httpStatus: 400, message: 'bad value' } : {}) });
  useStudio.getState().setSetting('blend_ratio', 7);
  ok('Start is refused when the engine refused a setting', await useRun.getState().start() === false && !sent('/api/swap').length);
  ok('and says so', /not saved/i.test(toasts()), toasts());
  refuse = false;
  ok('Start tries the save again and then renders', await useRun.getState().start() === true && sent('/api/swap').length === 1 && sent('/api/settings').at(-1).body.blend_ratio === 7);
}
{
  reset();
  answer = engine({ '/api/settings': (body) => (body.blend_ratio ? { httpStatus: 400, message: 'bad value' } : { blend_ratio: 0.5 }), '/api/state': () => ({ targets: clips, target_media_id: 'A', source_faces: ['data:a'] }) });
  useStudio.getState().setSetting('blend_ratio', 7);
  await useStudio.getState().settle();
  await useStudio.getState().boot({ replaced: true });
  requests.length = 0;
  await useRun.getState().start();
  ok('a refused edit is not carried into a project loaded after it', !sent('/api/settings').some((r) => r.body.blend_ratio) && sent('/api/swap').length === 1);
}
{
  reset();
  let release;
  answer = engine({ '/api/target/context': () => new Promise((resolve) => { release = () => resolve({}); }) });
  useStudio.getState().mapPerson('person-A', 0);
  const starting = useRun.getState().start();
  await tick(5);
  ok('Start waits for a person mapping still being saved', !sent('/api/swap').length);
  release?.();
  ok('and then renders', await starting === true);
}
{
  reset();
  let lost = true;
  answer = engine({ '/api/swap': () => { if (lost) throw new TypeError('Failed to fetch'); return { status: 'started', replayed: true }; } });
  await useRun.getState().start();
  lost = false;
  useRun.setState({ busy: '' });
  await useRun.getState().start();
  let ids = sent('/api/swap').map((r) => r.body.command_id);
  ok('pressing Start again after a lost answer repeats the same command', ids.length === 2 && ids[0] === ids[1], ids.join(' '));
  ok('a repeat is not announced as a new render', !useRun.getState().progress.processing);
  await useRun.getState().start();
  ids = sent('/api/swap').map((r) => r.body.command_id);
  ok('once answered, the next Start is a new command', ids[2] !== ids[1]);
  lost = true;
  await useRun.getState().start();
  useStudio.setState({ settings: { ...useStudio.getState().settings, blend_ratio: 0.1 } });
  await useRun.getState().start();
  ids = sent('/api/swap').map((r) => r.body.command_id);
  ok('a changed setup is a new command too', ids.at(-1) !== ids.at(-2));
}

console.log('── settings saved in another tab ───────────────────────────');
{
  reset();
  const theirs = { ...useStudio.getState().settings, blend_ratio: 0.3 };
  answer = () => theirs;
  await useStudio.getState().syncSettings();
  ok('are taken over when this tab comes back', useStudio.getState().settings.blend_ratio === 0.3);
  useStudio.getState().setSetting('blend_ratio', 0.9);
  await useStudio.getState().syncSettings();
  ok('but not over an edit that is not saved yet', useStudio.getState().settings.blend_ratio === 0.9);
  await useStudio.getState().settle();
  let release;
  answer = (path, body) => (body.blend_ratio ? {} : new Promise((resolve) => { release = () => resolve(theirs); }));
  const reading = useStudio.getState().syncSettings();
  await tick(5);
  useStudio.getState().setSetting('blend_ratio', 0.7);
  release();
  await reading;
  ok('nor over one made while they were being read', useStudio.getState().settings.blend_ratio === 0.7);
}

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
