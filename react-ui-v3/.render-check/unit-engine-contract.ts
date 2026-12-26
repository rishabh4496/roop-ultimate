// The payload fields are the engine's own: the selection half is 1.0's builders called with the same inputs, and every
// setting in app/settings.schema.json rides along. Also: the whole layer loads, and it keeps its own storage names.
import assert from 'node:assert/strict';
import schema from '@schema';
import * as faceMapping from '@engine/components/faceswap/faceMapping.js';
import * as selection from '@engine/components/faceswap/processingSelection.js';
import * as mouth from '@engine/components/faceswap/mouthCustody.js';
import { ok, installBrowser } from './unit-engine-env';

export default async function () {
  installBrowser();
  const { buildEnginePayload } = await import('../src/engine/payload');

  const settings = Object.fromEntries(Object.entries(schema.settings).map(([key, s]) => [key, (s as { default?: unknown }).default ?? null]));
  const people = { targetGroups: [0, 1, 1], targetPersonIds: ['tp_a', 'tp_b', 'tp_b'], selTargetFace: 2, selectedTargetPersonId: 'tp_b' };
  const mappings = [{}, { tp_a: 0, tp_b: 1 }, { tp_a: -1, tp_b: 0 }, { tp_a: -1, tp_b: -1 }, { 0: 1, 1: -1 }];
  let compared = 0;
  for (const mode of ['Selected face', 'Selected people', 'All faces', 'First found', 'All input faces']) {
    for (const map of mappings) {
      for (const who of [people, { targetGroups: [], targetPersonIds: [], selTargetFace: 0, selectedTargetPersonId: null }]) {
        const studio = {
          settings: { ...settings, face_detection_mode: mode }, sources: ['a', 'b'], sourcesInfo: [{ id: 'src-a', name: 'A' }, { id: 'src-b', name: 'B' }], selectedSource: 1,
          targets: [{ media_id: 'm1', name: 'c.mp4', frames: 90 }], selectedTarget: 0, targetMediaId: 'm1', faceMapping: map, selectedReferenceFaceId: 'ref-1', selectionVersion: 7, ...who,
        };
        const inputs = { ...who, faceMapping: map, sourceCount: 2, faceSelection: mode, selectedSource: 1, sourceIdentityIds: ['src-a', 'src-b'] };
        const state = faceMapping.buildTargetSelectionState({ ...inputs, targetReferenceIndex: who.selTargetFace, targetMediaIndex: 0, selectedReferenceFaceId: 'ref-1' });
        const sent = buildEnginePayload(studio, { requestId: 'r1' });
        const by1 = {
          face_mapping: faceMapping.buildFaceMappingArray(inputs),
          target_person_source_mapping: faceMapping.stableTargetSourceMapping(inputs),
          selection_state: state,
          processing_selection: selection.buildProcessingSelection({ ...inputs, targetMediaId: 'm1', selectedReferenceFaceId: 'ref-1', selectionState: state, selectionVersion: 7, requestId: 'r1' }),
          ...mouth.requestFields(studio.settings),
        };
        assert.deepEqual(Object.fromEntries(Object.keys(by1).map((k) => [k, sent[k]])), by1, `${mode} ${JSON.stringify(map)}`);
        compared += 1;
        const missing = Object.keys(settings).filter((k) => !(k in sent));
        ok('no setting is left out', missing.length === 0, missing);
      }
    }
  }
  ok('the selections were compared', compared === 50);

  // ── everything loads: an alias or a name that 1.0 no longer has fails here, not in a screen ──
  const modules = import.meta.glob(['../src/engine/**/*.ts', '../src/state/**/*.ts']);
  const door = await modules['../src/engine/index.ts']!() as Record<string, unknown>;
  const loaded = await Promise.all(Object.values(modules).map((load) => load())) as Array<Record<string, unknown>>;
  ok('every module of the layer loads', loaded.length > 60, loaded.length);
  const holes = [...loaded.flatMap((m) => Object.entries(m)), ...Object.entries(door)].filter(([, v]) => v === undefined).map(([k]) => k);
  ok('no export is empty', holes.length === 0, holes);

  // ── this client's storage never collides with 1.0's or 2.0's ──
  const text = Object.entries(import.meta.glob(['../src/engine/**/*.ts', '../src/state/**/*.ts'], { query: '?raw', import: 'default', eager: true }) as Record<string, string>);
  const foreign = text.flatMap(([file, code]) => [...code.matchAll(/['"`](roop\.[\w.]+)['"`]/g)].filter(([, key]) => !key!.startsWith('roop.v3.')).map(([, key]) => `${file}: ${key}`));
  ok('storage names start with roop.v3.', foreign.filter((f) => !f.includes('roop.review_receipt')).length === 0, foreign);
}
