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
  confirm: (message) => { prompts.push(message); return confirmAnswer; },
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
await useRun.getState().control('resume');
ok('cancelled resume sends no request', requests.filter((r) => r.path === '/api/resume').length === resumeCount);
confirmAnswer = true;
await useRun.getState().control('resume');
const resume = requests.findLast((r) => r.path === '/api/resume');
ok('confirmed resume sends consent_attested true', resume?.body?.consent_attested === true);

globalThis.__RENDER_CHECK_FAILURES__ = failures;
console.log(failures ? `\n${failures} FAILED` : '\nall passed');
