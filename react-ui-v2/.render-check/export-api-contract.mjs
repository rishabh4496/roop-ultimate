import { FACESWAP_DEFAULTS } from '@engine/components/faceswap/defaults.js';
import { ATIER_PRESETS } from '../src/engine/atier/controls';
import { BUILTIN_PRESETS } from '../src/engine/presets';

globalThis.window = { location: { origin: 'http://127.0.0.1' } };
const { buildEnginePayload, splitSegmentJobs } = await import('../src/engine/payload.js');

const clip = {
  settings: { ...FACESWAP_DEFAULTS, face_detection_mode: 'Selected people' },
  targets: [{ name: 'clip.mp4', frames: 30 }],
  targetMediaId: 'media-contract',
  targetGroups: [0, 1],
  targetPersonIds: ['tp_person_a', 'tp_person_b'],
  sources: ['thumb-a', 'thumb-b'],
  sourcesInfo: [{ id: 'bank-a', name: 'bank-a.fsz' }, { id: 'bank-b', name: 'bank-b.fsz' }],
  faceMapping: { tp_person_a: 1, tp_person_b: 0 },
};

console.log(JSON.stringify({
  studioDefaults: FACESWAP_DEFAULTS,
  presets: [...BUILTIN_PRESETS, ...ATIER_PRESETS].map(({ id, patch }) => [id, patch]),
  jobs: splitSegmentJobs(clip, 3),
  checkpoint: buildEnginePayload({
    ...clip,
    clipFx: { 'media-contract': {
      markers: [11, 21],
      curves: { expression_neutral_factor: [{ frame: 11, value: 0.65 }] },
      audio: { override_audio_path: 'dub.wav', audio_offset_ms: 0 },
    } },
  }),
}));
globalThis.__RENDER_CHECK_FAILURES__ = 0;
