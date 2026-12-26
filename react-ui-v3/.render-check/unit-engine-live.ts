// The live camera never starts without a yes given in the dialog.
import { answerWith, ok, pretendEngine } from './unit-engine-env';

export default async function () {
  let accepted = false;
  let prompt = '';
  const { requests } = pretendEngine(() => ({ starting: true }));
  const off = answerWith((message) => { prompt = message; return accepted; });
  const { requestLiveCameraStart } = await import('../src/engine/useLive');
  const studio = {
    settings: { face_detection_mode: 'Selected face', selected_enhancer: 'None', blend_ratio: 0.8, max_face_distance: 0.65 },
    sources: ['data:image/png;base64,source'],
    sourcesInfo: [{ id: 'source-1', name: 'Source One' }],
    selectedSource: 0,
    targets: [{ media_id: 'studio-target', name: 'studio-target.mp4', frames: 80 }],
    selectedTarget: 0,
    targetMediaId: 'studio-target',
    targetPersonIds: ['person-1'],
    targetNames: ['Person One'],
    selectedTargetPersonId: 'person-1',
    targetGroups: [],
    faceMapping: {},
    selectedReferenceFaceId: null,
    selectionVersion: 3,
    frame: 1,
  };
  const request = { form: { cam: 2, res: '1280x720', fps: 30, interval: 6, obs: false, audio: false, source: 'webcam' },
    target: '', audioIn: '', audioOut: '', studio };

  // React supplies a click event as the first handler argument; it is not accepted as prior consent.
  const click = { type: 'click' };
  const cancelled = await requestLiveCameraStart({ ...request, consentAttested: click });
  ok('cancel prevents the live camera API request', cancelled.cancelled && requests.length === 0);
  ok('confirmation names live target, person, source and self-attestation',
    prompt.includes('Live capture: webcam device 2') && prompt.includes('Person One → Source One')
    && prompt.includes('cannot verify real-world permission'));

  accepted = true;
  const started = await requestLiveCameraStart({ ...request, consentAttested: click });
  ok('confirmed start sends explicit consent_attested true', !started.cancelled && requests.length === 1
    && requests[0].path === '/api/livecam/start' && requests[0].body.consent_attested === true);
  off();
}
