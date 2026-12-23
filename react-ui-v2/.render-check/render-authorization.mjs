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
globalThis.window = { location: { origin: 'http://127.0.0.1', host: '127.0.0.1' } };
let yes = true;
const { answerWith } = await import('./answer.mjs');
answerWith((message) => { prompt = message; return yes; });
const { consentScope, confirmAuthorization } = await import('../src/engine/run.js');
const scope = consentScope({ payload: { target_media_id: 'media-1', target_person_ids: ['person-1'],
  target_person_source_mapping: { 'person-1': 'source-1' } } }, studio);
ok('scope names target, person, and mapped source', scope.includes('clip.mp4 (media-1)')
  && scope.includes('Target people: Person One') && scope.includes('Person One → Source One'));
const two = { ...studio, targetPersonIds: ['person-1', 'person-1', 'person-2'], targetNames: [] };
const second = consentScope({ payload: { target_media_id: 'media-1', selected_target_person_id: 'person-2',
  target_person_source_mapping: { 'person-2': 'source-1' } } }, two);
ok('the second person picked is not called by the first one\'s name', second.includes('Target people: Person 2')
  && second.includes('Person 2 → Source One') && !second.includes('Person 1'), second);
ok('a person of another clip keeps their id', consentScope({ payload: { target_media_id: 'media-9', target_person_ids: ['tp_x'] } }, two).includes('Target people: tp_x'));

ok('authorization confirmation returns affirmative choice', await confirmAuthorization('rendering this target', [scope]));
ok('prompt describes self-attestation limits', prompt.includes('informed consent')
  && prompt.includes('cannot verify real-world permission'));
yes = false;
ok('cancel prevents authorization', !await confirmAuthorization('rendering this target', [scope]));

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
