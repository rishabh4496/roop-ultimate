let failures = 0;
const ok = (name, condition, detail = '') => {
  if (condition) console.log(`  PASS  ${name}`);
  else { failures += 1; console.log(`  FAIL  ${name}${detail ? `\n          ${detail}` : ''}`); }
};

let confirmAnswer = false;
const prompts = [];
const requests = [];
let nextToken = 1;
globalThis.window = {
  location: { origin: 'http://127.0.0.1', host: '127.0.0.1' },
};
globalThis.fetch = async (url, init) => {
  const path = new URL(url).pathname;
  const body = init?.body ? JSON.parse(init.body) : {};
  requests.push({ path, body });
  const data = path === '/api/preview/authorize'
    ? { preview_consent_id: `preview-token-${nextToken++}` }
    : path === '/api/preview'
      ? { image: 'data:image/png;base64,preview' }
      : path === '/api/resume'
        ? { status: 'resumed' }
        : { revoked: true };
  return new Response(JSON.stringify(data), { headers: { 'content-type': 'application/json' } });
};

const { answerWith } = await import('./answer.mjs');
answerWith((message) => { prompts.push(message); return confirmAnswer; });
const { useStudio } = await import('../src/engine/studio.js');
const { useRun } = await import('../src/engine/run.js');
const { paneRequest } = await import('../src/studio/preview/grid.js');
const { sweepRequest } = await import('../src/studio/preview/sweep.js');

const state = {
  settings: { face_detection_mode: 'Selected face', selected_enhancer: 'None', max_face_distance: 0.65, blend_ratio: 0.8 },
  sources: ['data:image/png;base64,source'],
  sourcesInfo: [{ id: 'source-1', name: 'Source One' }, { id: 'source-2', name: 'Source Two' }],
  selectedSource: 0,
  targets: [{ media_id: 'target-1', name: 'target-one.mp4', frames: 90 }],
  selectedTarget: 0,
  targetMediaId: 'target-1',
  targetGroups: [],
  targetPersonIds: ['person-1'],
  targetNames: ['Person One'],
  faceMapping: { 'person-1': 'source-1' },
  selectedTargetPersonId: 'person-1',
  selectionVersion: 7,
  frame: 1,
  previewMode: 'swap',
  previewRevision: 0,
  diagView: 'none',
};
useStudio.setState(state);

useStudio.setState({ targetPersonIds: [] });
await useStudio.getState().requestPreview();
ok('with nobody picked the plain frame is shown and nothing is asked', prompts.length === 0 && requests.length === 1 && !requests[0].body.preview_consent_id);
requests.length = 0;
useStudio.setState({ targetPersonIds: ['person-1'] });

await useStudio.getState().requestPreview();
ok('cancel sends no authorization or preview request', requests.length === 0);
ok('prompt names the target, selected person and source mapping', prompts[0]?.includes('target-one.mp4 (target-1)')
  && prompts[0]?.includes('Person One → Source One'));

confirmAnswer = true;
await useStudio.getState().requestPreview();
await useStudio.getState().requestPreview();
const authorizationsAfterReuse = requests.filter((r) => r.path === '/api/preview/authorize');
const previewsAfterReuse = requests.filter((r) => r.path === '/api/preview');
ok('repeated preview reuses one in-memory authorization', authorizationsAfterReuse.length === 1 && previewsAfterReuse.length === 2);
ok('swapped preview carries the returned authorization token', previewsAfterReuse.every((r) => r.body.preview_consent_id === 'preview-token-1'));

useStudio.setState({ selectedSource: 1 });
await useStudio.getState().requestPreview();
const revocations = requests.filter((r) => r.path === '/api/preview/consent/revoke');
const authorizationsAfterScopeChange = requests.filter((r) => r.path === '/api/preview/authorize');
ok('source mapping change revokes the prior scope and authorizes again',
  revocations.length === 1 && revocations[0].body.preview_consent_id === 'preview-token-1'
  && authorizationsAfterScopeChange.length === 2);

await useStudio.getState().setPreviewMode('original');
ok('selecting Original revokes the current authorization', requests.filter((r) => r.path === '/api/preview/consent/revoke').length === 2);
const gridPreview = paneRequest({ id: 'swapper', key: 'swap_model' }, 'realswap', useStudio.getState(), 1, null, 'preview-token-grid');
const gridUpscale = paneRequest({ id: 'upscale' }, 'esrganx2', useStudio.getState(), 1, 'data:image/png;base64,base', 'preview-token-upscale');
const sweepPreview = sweepRequest(useStudio.getState(), 1,
  { id: 'blend_ratio', values: [0.4, 0.7, 1] },
  { id: 'mask_erode_dilate_radius', values: [-8, 0, 8] }, 'preview-token-sweep');
ok('grid swap and upscale payloads carry the current token', gridPreview.body.preview_consent_id === 'preview-token-grid'
  && gridUpscale.body.preview_consent_id === 'preview-token-upscale');
ok('sweep payload carries the current token', sweepPreview.preview_consent_id === 'preview-token-sweep');

const resumeCount = requests.filter((r) => r.path === '/api/resume').length;
useRun.setState({ busy: '', progress: { ...useRun.getState().progress, processing: true, paused: true } });
confirmAnswer = false;
(await import('../src/engine/consent.js')).forgetAuthorizations();
await useRun.getState().control('resume');
ok('cancelled resume sends no request', requests.filter((r) => r.path === '/api/resume').length === resumeCount);
confirmAnswer = true;
await useRun.getState().control('resume');
const resume = requests.findLast((r) => r.path === '/api/resume');
ok('confirmed resume sends consent_attested true', resume?.body?.consent_attested === true);

// Another render replaces this one while the question is open.
const { useAsk, closeAsk } = await import('../src/engine/ask.js');
const resumed = requests.filter((r) => r.path === '/api/resume').length;
useRun.setState({ busy: '', progress: { ...useRun.getState().progress, processing: true, paused: true, started_at: 1 } });
(await import('../src/engine/consent.js')).forgetAuthorizations();
const swapRender = useAsk.subscribe(({ ask }) => { if (ask) useRun.setState({ progress: { ...useRun.getState().progress, started_at: 2 } }); });
await useRun.getState().control('resume');
swapRender();
ok('a yes given for one render does not resume another', requests.filter((r) => r.path === '/api/resume').length === resumed);

// Two scopes at once: the first question is out of date, so only the second one counts.
await useStudio.getState().setPreviewMode('original');
const { authorizePreview } = await import('../src/engine/consent.js');
useAsk.setState({ ask: { title: 'something else', facts: [], run: async () => {} } }, true);
const before = prompts.length;
const old = authorizePreview({ target_media_id: 'x', selected_source_id: 'a' }, state);
const fresh = authorizePreview({ target_media_id: 'x', selected_source_id: 'b' }, state);
closeAsk();
const [oldId, freshId] = await Promise.all([old, fresh]);
ok('a question about an old choice is not asked, and gives no permission', oldId === null && typeof freshId === 'string' && prompts.slice(before).filter((p) => p.startsWith('Authorize')).length === 1,
  JSON.stringify([oldId, freshId, prompts.slice(before)]));

// One yes covers the preview, the render and a resume of the same clip, person and source; anything new is asked.
const { confirmJobs, forgetAuthorizations } = await import('../src/engine/consent.js');
forgetAuthorizations();
useStudio.setState({ ...state, selectedSource: 0 });
await useStudio.getState().setPreviewMode('swap');
const asked = async (work) => { const n = prompts.length; const answer = await work(); return [prompts.length - n, answer]; };
const job = (over = {}) => ({ target_media_id: 'target-1', face_detection_mode: 'Selected face', target_person_ids: ['person-1'], target_person_source_mapping: { 'person-1': 'source-1' }, ...over });
const render = (over) => asked(() => confirmJobs('rendering this target', [job(over)], state));
const same = (got, want) => JSON.stringify(got) === JSON.stringify(want);
confirmAnswer = false;
ok('a no is not remembered', same(await render(), [1, false]) && same(await render(), [1, false]));
confirmAnswer = true;
ok('the first preview asks', (await asked(() => useStudio.getState().requestPreview()))[0] === 1);
await useStudio.getState().setPreviewMode('original');
await useStudio.getState().setPreviewMode('swap');
ok('swap off and on does not ask again', (await asked(() => useStudio.getState().requestPreview()))[0] === 0);
confirmAnswer = false; // from here an unexpected question would answer no
ok('the render of the same scope does not ask again', same(await render(), [0, true]));
ok('swapping everybody instead of the picked person asks', same(await render({ face_detection_mode: 'All faces' }), [1, false]));
ok('another clip asks', same(await render({ target_media_id: 'target-2' }), [1, false]));
ok('another source asks', same(await render({ target_person_source_mapping: { 'person-1': 'source-2' } }), [1, false]));
ok('one more person asks', same(await render({ target_person_ids: ['person-1', 'person-2'], target_person_source_mapping: { 'person-1': 'source-1', 'person-2': 'source-1' } }), [1, false]));
ok('one new job in a queue asks', same(await asked(() => confirmJobs('starting the queue', [job(), job({ target_media_id: 'target-2' })], state)), [1, false]));
confirmAnswer = true;
const everybody = (extra) => asked(() => confirmJobs('rendering this target', [job({ face_detection_mode: 'All faces' })], { ...state, sourcesInfo: [...state.sourcesInfo, ...extra] }));
ok('swapping everybody is remembered until a source is added', same(await everybody([]), [1, true]) && same(await everybody([]), [0, true])
  && same(await everybody([{ id: 'source-3' }]), [1, true]));
const slot = { target_person_source_mapping: { 'person-1': 'memory-slot-0' } };
ok('a source without a lasting id is asked every time', same(await render(slot), [1, true]) && same(await render(slot), [1, true]));
forgetAuthorizations();
ok('withdrawn permission is asked again', same(await render(), [1, true]));

globalThis.__RENDER_CHECK_FAILURES__ = failures;
console.log(failures ? `\n${failures} FAILED` : '\nall passed');
