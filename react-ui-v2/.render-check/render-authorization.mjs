let failures = 0;
const ok = (name, cond) => {
  if (cond) { console.log(`  PASS  ${name}`); return; }
  failures += 1;
  console.log(`  FAIL  ${name}`);
};

const studio = {
  targets: [{ name: 'clip.mp4' }], selectedTarget: 0, targetMediaId: 'media-1',
  targetPersonIds: ['person-1'], targetNames: ['Person One'], faceMapping: { 'person-1': 'source-1' },
  sourcesInfo: [{ id: 'source-1', name: 'Source One' }], selectedSource: 0,
};
let prompt = '';
globalThis.window = { location: { origin: 'http://127.0.0.1', host: '127.0.0.1' },
  confirm: (message) => { prompt = message; return true; } };
const { consentScope, confirmAuthorization } = await import('../src/engine/run.js');
const scope = consentScope({ payload: { target_media_id: 'media-1', target_person_ids: ['person-1'],
  target_person_source_mapping: { 'person-1': 'source-1' } } }, studio);
ok('scope names target, person, and mapped source', scope.includes('clip.mp4 (media-1)')
  && scope.includes('person-1') && scope.includes('Person One → Source One'));

ok('authorization confirmation returns affirmative choice', confirmAuthorization('rendering this target', [scope]));
ok('prompt describes self-attestation limits', prompt.includes('informed consent')
  && prompt.includes('cannot verify real-world permission'));
globalThis.window.confirm = () => false;
ok('cancel prevents authorization', !confirmAuthorization('rendering this target', [scope]));

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
