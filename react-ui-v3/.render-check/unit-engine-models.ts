// The pure models: capability join, observatory, review desk and bench, redaction, terminal lines, A-tier registry.
import { installBrowser, ok } from './unit-engine-env';

export default async function () {
  installBrowser();
  {
  const { choiceState, fileState, joinCapabilities } = await import('../src/engine/models/modelCapability');
  const { activity, frameRatio, elapsedSeconds } = await import('../src/engine/models/observatory');

  const meta = {
    swap_models: ['hyperswap', 'inswapper'],
    enhancers: [],
    providers: ['cuda', 'cpu'],
    active_provider: 'cpu',
    available_providers: ['cpu'],
  };
  const integrity = {
    phase: 'done',
    busy: false,
    files: [
      { file: 'a.onnx', family: 'swap', required: true, status: 'ok', bytes_total: 10 },
      { file: 'b.onnx', family: 'swap', required: true, status: 'corrupt', error: 'hash mismatch' },
      { file: 'c.onnx', family: 'swap', required: false, status: 'missing' },
    ],
  };

  // capability join
  {
    const cap = joinCapabilities({ meta, settings: { swap_model: 'hyperswap', provider: 'cuda' }, integrity, helpers: [{ id: 'xseg', title: 'XSeg', ready: false }] });
    ok('only families the engine lists appear', cap.families.map((f) => f.key).join() === 'swap_model');
    ok('the selected option is the setting', cap.families[0].selected === 'hyperswap');
    ok('a required corrupt file blocks readiness', cap.ready === false && cap.blocked.length === 1);
    ok('a blocked file carries its reason', cap.blocked[0].file === 'b.onnx' && cap.blocked[0].reason === 'hash mismatch');
    ok('an optional missing file does not block', !cap.blocked.some((b) => b.file === 'c.onnx'));
    ok('a provider is active only when the engine says so', cap.providers.find((p) => p.name === 'cpu').active && !cap.providers.find((p) => p.name === 'cuda').active);
    ok('the selected provider is the setting', cap.providers.find((p) => p.name === 'cuda').selected === true);
    ok('helpers carry readiness', cap.helpers[0].ready === false);
  }
  {
    const cap = joinCapabilities({ meta, settings: {}, integrity: { phase: 'done', busy: false, files: [integrity.files[0]] } });
    ok('all required files verified => ready', cap.ready === true && cap.checked === true);
    const engines = { swap_engines: [{ name: 'hyperswap', state: 'ready', reason: '', files: [] }, { name: 'inswapper', state: 'unavailable', reason: 'x.onnx: not installed', files: [] }], families: { mask_engine: [{ name: 'DFL XSeg', state: 'ready' }] } };
    ok('a choice the engine does not answer for is unknown', choiceState(engines, 'selected_enhancer', 'GFPGAN').state === 'unknown' && choiceState(null, 'swap_model', 'hyperswap').state === 'unknown');
    ok('the second mask reads the mask list', choiceState(engines, 'mask_engine_2', 'DFL XSeg').state === 'ready');
    const join = (swap, signing) => joinCapabilities({ meta, settings: { swap_model: swap }, integrity: { phase: 'done', files: [] }, engines, signing });
    ok('a selected model that cannot run blocks readiness, with its reason', join('inswapper').ready === false && join('inswapper').setup[0].reason === 'x.onnx: not installed');
    ok('a selected model that can run is ready', join('hyperswap', { status: 'ok' }).ready === true);
    ok('output that cannot be signed blocks readiness', join('hyperswap', { status: 'unavailable', reason: 'no signer' }).ready === false);
    ok('no answer about signing is not a yes', join('hyperswap', { status: 'unknown' }).ready === false);
    const held = { file: 'a', required: true, status: 'missing', integrity_status: 'verified', admission_status: 'blocked' };
    ok('a verified file without a licence is not called missing', fileState(held) === 'blocked' && /licence not approved/.test(joinCapabilities({ integrity: { phase: 'done', files: [held] } }).blocked[0].reason));
    ok('a file that is not there stays missing', fileState({ ...held, integrity_status: 'missing' }) === 'missing');
    ok('no selection shows null, not a guess', cap.families[0].selected === null);
  }
  {
    const cap = joinCapabilities({ meta, integrity: { phase: 'unavailable', files: [] } });
    ok('an unanswered engine is unchecked, never ready', cap.checked === false && cap.ready === false);
    ok('no integrity at all is unchecked', joinCapabilities({ meta }).checked === false);
  }

  // render observatory
  {
    ok('a ratio from valid counters', frameRatio({ done: 30, total: 120 }) === 0.25);
    ok('a zero total is unknown', frameRatio({ done: 0, total: 0 }) === null);
    ok('done above total is unknown', frameRatio({ done: 5, total: 4 }) === null);
    ok('a fractional count is unknown', frameRatio({ done: 1.5, total: 4 }) === null);
    ok('a missing counter is unknown', frameRatio({}) === null);
    ok('a boolean, NaN or text count is unknown', [true, NaN, '5'].every((done) => frameRatio({ done, total: 10 }) === null));
    ok('elapsed from the backend start epoch', elapsedSeconds(1000, 1005000) === 5);
    ok('elapsed without a start is unknown', elapsedSeconds(0, 1005000) === null);
    ok('every frame done is not a finished file', activity({}, 1, { S3: { state: 'DONE' }, S4: { state: 'PENDING' } }) === 'Frames done, finishing the file');
    ok('the file being checked is said', activity({}, 1, { S3: { state: 'DONE' }, S4: { state: 'RUNNING' } }) === 'Writing and checking the file');
    ok('a finished scan is not a finished swap', activity({}, 1, { S2: { state: 'RUNNING' } }) === 'Finding and following faces');
    ok('pausing and paused differ', activity({ pause_requested: true }, 0.5) !== activity({ paused: true }, 0.5));
  }

  }
  {
  const { deriveReviewItems, reviewReceipt, targetFor, videosToReview } = await import('../src/engine/models/reviewDesk');
  const { itemsFor, loopOf, nextOpen, planFacts, repairOf, statusText, summaryOf } = await import('../src/engine/models/reviewBench');
  const { redact } = await import('../src/engine/models/redact');
  const { matchesText } = await import('../src/engine/models/termModel');

  const bench = { first_frame: 11, frames: 200, output: { name: 'a.mp4' }, events: [
    { seq: 1, kind: 'review', reason: 'target_ambiguity', frame: 60, last_frame: 70, answer: 'abstain', answers: ['approved_selection', 'abstain'] },
    { seq: 2, kind: 'review', reason: 'protected_occlusion', frame: 20, last_frame: 20, answer: '', answers: ['approved_selection', 'abstain'] },
    { seq: 3, kind: 'qc', reason: 'candidate_reference_diff', frame: 11, last_frame: 210, answer: 'original', answers: ['approved_selection', 'original'] },
    { seq: 4, kind: 'qc', reason: 'export_failure', frame: 11, last_frame: 11, answer: '', answers: [] }] };
  ok('what was left alone and what was swapped are two lists, in clip order', itemsFor(bench, 'left').map((e) => e.seq).join() === '4,2,1' && itemsFor(bench, 'swapped').map((e) => e.seq).join() === '3');
  ok('the next open item goes round, skips what has no question, and ends', nextOpen(itemsFor(bench, 'left'), 1)?.seq === 2 && nextOpen(itemsFor(bench, 'swapped'), 3) === null);
  ok('a loop stays inside the clip and is bounded', loopOf(bench, bench.events[1]).join() === '14,26' && loopOf(bench, bench.events[2]).join() === '11,130');
  ok('only a decision can be acted on', repairOf(bench.events[1]) === null && repairOf(bench.events[0]) === null && repairOf(bench.events[2]).mode === 'original');
  ok('the plan says what else is encoded and what stays', planFacts({ mode: 'original', owned: [11, 60], render: [11, 60], changed_settings: [] }, bench).join(' ').includes('Frames 11–60 are encoded once more'));
  ok('the plan names settings that differ', planFacts({ mode: 'swap', owned: [11, 60], render: [11, 160], changed_settings: ['swap_model'] }, bench).some((f) => f.includes('swap_model')));
  ok('nothing to divide by reads as not known, never as 0%', summaryOf({ answered: 0, items: 0, coverage: null, eligible: 0, abstention_eligible: null, false_additions: 0 }).includes('not known'));
  ok('an unknown status is never shown as swapped', statusText('NEW_ONE') === 'left alone (new one)');

  const clean = { ok: true, state: 'DONE', frames: 10, expected_frames: 10, problems: [], orphans: [], color_preserved: true, output: 'C:\\out\\a.mp4' };
  const bad = { ok: false, state: 'FAILED', frames: 8, expected_frames: 10, problems: ['short write'], orphans: ['x.part'], color_preserved: false, output: 'b.mp4' };
  const run = (time, s4, s2) => ({ time, outputs: ['z.mp4'], report: { stages: { STAGE_4_FINALIZE: s4, ...(s2 ? { STAGE_2_ACTIVE_PREPASS: s2 } : {}) } } });

  const clean1 = deriveReviewItems([run(100, clean, { verified_target_frames: 5 })]);
  ok('a clean finalize yields no items', clean1.items.length === 0 && clean1.verifiedRuns === 1);

  const r = deriveReviewItems([run(200, bad, { verified_target_frames: 0 })]);
  const reasons = r.items.map((i) => i.reason).sort();
  ok('a bad finalize yields failure, frame mismatch, orphans, colour and no-face items',
    JSON.stringify(reasons) === JSON.stringify(['COLOR_NOT_PRESERVED', 'FINALIZE_FAILED', 'FRAME_COUNT_MISMATCH', 'NO_VERIFIED_FACES', 'ORPHAN_SEGMENTS']));
  ok('the output name comes from the finalize record', r.items.every((i) => i.output === 'b.mp4'));
  ok('frame is always unknown (null)', r.items.every((i) => i.frame === null));
  ok('the finalize detail carries the engine problem text', r.items.find((i) => i.reason === 'FINALIZE_FAILED').detail === 'short write');

  const missing = deriveReviewItems([{ time: 50, outputs: ['old.mp4'] }, run(60, clean, null)]);
  ok('a run without a finalize report is unverified, not clean', missing.unverifiedRuns === 1 && missing.verifiedRuns === 1 && missing.items.length === 0);

  const dup = deriveReviewItems([run(300, bad, null), run(300, bad, null)]);
  ok('identical runs are deduped', dup.items.filter((i) => i.reason === 'FINALIZE_FAILED').length === 1);

  const order = deriveReviewItems([
    run(100, { ...clean, orphans: ['o'] }, null),
    run(300, bad, null),
  ]);
  ok('newest first', order.items[0].time === 300 && order.items[order.items.length - 1].time === 100);
  const same = deriveReviewItems([run(400, { ...clean, problems: ['minor'] }, null), run(400, { ...clean, color_preserved: false }, null)]);
  ok('same time: higher severity first', same.items[0].severity === 'medium' && same.items[1].severity === 'low');

  const none = deriveReviewItems(undefined);
  ok('missing entries give an empty, honest result', none.runs === 0 && none.items.length === 0);
  const junk = deriveReviewItems([null, 'x', 3, { time: 1 }]);
  ok('malformed rows are skipped without throwing', junk.runs === 1 && junk.unverifiedRuns === 1 && junk.items.length === 0);

  const videos = videosToReview({ videos: [{ video: 'ana.mp4', frames: 90, outcome: { swapped: 80 }, exceptions: [{ status: 'OCCLUSION', reason: 'covered', track: 2, frames: 10, ranges: [[11, 20], ['x', 2]] }] }] });
  ok('ranges are kept as sent, malformed ones dropped', JSON.stringify(videos[0].exceptions[0].ranges) === '[[11,20]]');
  ok('no report gives nothing to review', videosToReview(null).length === 0 && videosToReview({ videos: 'x' }).length === 0);
  ok('a clip is matched only when its name is unique', targetFor('a', [{ name: 'b' }, { name: 'a' }]) === 1 && targetFor('a', [{ name: 'a' }, { name: 'a' }]) === -1);

  for (const [text, want] of [
    ['open C:\\Users\\ana\\my clips\\holiday one.mp4 failed', 'open <path> failed'],
    ['saved G:/out/x.mp4', 'saved <path>'],
    ['read \\\\nas\\share\\x.png ok', 'read <path> ok'],
    ['from "/home/ana/x.mov"', 'from "<path>"'],
    ['Processing ana_smith.mp4 took 3 secs', 'Processing <file>.mp4 took 3 secs'],
    ['token=abc123 sent', 'token=<hidden> sent'],
    ['HF_TOKEN=hf_abc loaded', 'HF_TOKEN=<hidden> loaded'],
    ['Authorization: Bearer eyJh.abc', 'Authorization: <hidden>'],
    ['saved C:\\Users\\ana\\Holiday Trip', 'saved <path>'],
    ['from /home/ana/my clips/x.mov done', 'from <path> done'],
    ['saved ana_report.json', 'saved <file>.json'],
    ['GPU 41% · 38.2 fps · frame 12/90', 'GPU 41% · 38.2 fps · frame 12/90'],
    ['ratio 3/4 on S3: ok', 'ratio 3/4 on S3: ok'],
  ]) ok(`redact: ${text}`, redact(text) === want || (console.log(`          got ${redact(text)}`), false));

  ok('a known name with spaces goes whole', redact('Processing ana smith.mp4 took 3 secs', ['ana smith.mp4']) === 'Processing <file> took 3 secs');
  const receipt = JSON.stringify(reviewReceipt({ review: deriveReviewItems([run(200, { ...bad, problems: ['short write to C:\\out\\ana.mp4'] }, null)]), videos, settings: { swap_model: 'inswapper', output_path: 'C:\\secret' },
    engines: { swap_engines: [{ name: 'inswapper', files: [{ file: 'inswapper_128.onnx', sha256: 'f'.repeat(64), rights: 'OWNER_LOCAL', state: 'ready' }] }] }, created: 'now' }));
  ok('the saved report has no clip name, folder or other setting', !/ana|secret|out\\/.test(receipt));
  ok('it has the model hash, the ranges and no identity claim', receipt.includes('f'.repeat(64)) && receipt.includes('[11,20]') && receipt.includes('"identity_verified":false'));
  ok('log search needs every word', matchesText({ src: 'gpu', msg: 'Swap started' }, 'swap gpu') && !matchesText({ src: 'gpu', msg: 'Swap started' }, 'swap cpu') && matchesText({ src: '', msg: 'x' }, ''));

  }
  {

  const A = await import('../src/engine/atier/controls');
  const SM = await import('../src/engine/models/sceneMarkers');
  const OV = await import('@engine/components/faceswap/timeline/overrides.js');
  const CM = await import('@engine/components/faceswap/curves/curveModel.js');
  const D = await import('../src/engine/models/diagnostics');

  // tracking readout
  {
    const { trackingRows } = await import('../src/engine/models/runMonitor');
    const set = { tracking_engine: 'samurai_sentry_tapnext', tracking_speed_mode: 'adaptive_fast' };
    const text = (d) => trackingRows(d).map((r) => r.join(': ')).join('; ');
    ok('before the stage is done only the settings are shown', text({ settings: set, job: null }) === 'Tracker: samurai_sentry_tapnext · adaptive_fast');
    ok('classic claims no lock', text({ settings: { tracking_engine: 'classic' }, job: { lock: 'on' } }) === 'Tracker: classic');
    const failed = text({ settings: set, job: { lock: 'failed', people: 'failed', points: 'off' } });
    ok('a part that failed or did not run says so', failed.includes('SAM 2 failed') && failed.includes('did not run') && failed.includes('stay as tracked'), failed);
  }

  // engine away
  {
    const { awayText } = await import('../src/engine/run');
    ok('busy and gone are told apart', awayText({ online: false, stalled: true })?.includes('busy') && awayText({ online: false, stalled: false })?.includes('not answering'));
  }

  // A-tier registry
  {
    const v = (s) => (k) => s[k];
    ok('hybrid gate needs RealityUX and a non-legacy compositor',
      A.gateOpen('hybrid', v({ mask_engine: 'RealityUX', compositing_mode: 'multiband' }))
      && !A.gateOpen('hybrid', v({ mask_engine: 'RealityUX', compositing_mode: 'legacy' }))
      && !A.gateOpen('hybrid', v({ mask_engine: 'XSeg', compositing_mode: 'multiband' })));
    ok('not_hybrid is the complement', A.gateOpen('not_hybrid', v({ mask_engine: 'XSeg' })));
    ok('restorer gate closes on None', !A.gateOpen('restorer', v({ selected_enhancer: 'None' })) && A.gateOpen('restorer', v({ selected_enhancer: 'GPEN 256' })));
    const pyr = A.fieldOf('detector_scale_pyramid');
    ok('detector fallback maps auto/none', A.switchState(pyr, 'auto') && !A.switchState(pyr, 'none') && A.switchValue(pyr, false) === 'none');
    const fc = A.fieldOf('far_cheek_feather');
    ok('extreme-yaw safeguard maps 1/0', A.switchValue(fc, true) === 1 && A.switchValue(fc, false) === 0 && A.switchState(fc, 0.5));
    ok('raising acquire past the hold drags the hold up', A.patchFor('max_face_distance', 1.0, { track_hold_distance: 0.95 }).track_hold_distance === 1.0);
    ok('lowering the hold under acquire is repaired', A.patchFor('track_hold_distance', 0.5, { max_face_distance: 0.75 }).track_hold_distance === 0.75);
    ok('hold 0 (off) is left alone', A.patchFor('track_hold_distance', 0, { max_face_distance: 0.75 }).track_hold_distance === 0);
    ok('every preset keeps hold >= acquire', A.ATIER_PRESETS.every((p) => A.hysteresisErrors(p.patch).length === 0));
    ok('four presets, cinema the default', A.ATIER_PRESETS.length === 4 && A.ATIER_PRESETS.filter((p) => p.recommended).map((p) => p.id).join() === 'cinema');
    const keys = new Set(A.FIELD_KEYS);
    ok('preset keys include every registry key a preset touches', A.ATIER_PRESETS.every((p) => Object.keys(p.patch).every((k) => keys.has(k) || A.ATIER_PRESET_KEYS.includes(k))));
  }

  // scene keyframe markers
  {
    const total = 300;
    const scenes = SM.scenesOf([120, 1, 250, 999], total);
    ok('cuts become tiling scenes (frame 1 and out-of-range cuts dropped)',
      JSON.stringify(scenes.map((s) => [s.start, s.end])) === JSON.stringify([[1, 119], [120, 249], [250, 300]]));
    ok('no cut = one scene', SM.scenesOf([], 50).length === 1 && SM.scenesOf([], 50)[0].end === 50);
    ok('the four parameters are the brief\'s', SM.SCENE_PARAMS.map((p) => p.id).join() === 'mask_erosion,color_mode,expression_factor,similarity');
    ok('colour mode has no curve (an enum is lock-only)', SM.SCENE_PARAMS.find((p) => p.id === 'color_mode').curve === null);

    const P = Object.fromEntries(SM.SCENE_PARAMS.map((p) => [p.id, p]));
    const sc = scenes[1];
    let fx = { overrides: [], curves: {} };
    fx = { ...fx, ...SM.scenePatch(fx, sc, P.mask_erosion, 'lock', -6, total) };
    fx = { ...fx, ...SM.scenePatch(fx, sc, P.color_mode, 'lock', 'RCT', total) };
    ok('two locks share ONE scene override over the scene', fx.overrides.length === 1 && fx.overrides[0].start === 120 && fx.overrides[0].end === 249
      && fx.overrides[0].params.mask_erosion === -6 && fx.overrides[0].params.color_mode === 'RCT');
    ok('paramState reads a lock', SM.paramState(fx, sc, P.mask_erosion).mode === 'lock' && SM.paramState(fx, sc, P.mask_erosion).value === -6);

    fx = { ...fx, ...SM.scenePatch(fx, sc, P.mask_erosion, 'interp', -6, total) };
    ok('lock -> interp moves the value to a key at the scene start',
      fx.overrides[0].params.mask_erosion === undefined && fx.curves.mask_erosion?.length === 1 && fx.curves.mask_erosion[0].frame === 120);
    ok('the other locked parameter is untouched', fx.overrides[0].params.color_mode === 'RCT');

    fx = { ...fx, ...SM.scenePatch(fx, sc, P.color_mode, 'clip', undefined, total) };
    ok('clearing the last lock removes the scene override', fx.overrides.length === 0);
    fx = { ...fx, ...SM.scenePatch(fx, sc, P.mask_erosion, 'clip', undefined, total) };
    ok('clip clears the key', (fx.curves.mask_erosion || []).length === 0 && SM.paramState(fx, sc, P.mask_erosion).mode === 'clip');

    // Interp between two scenes: frame values ramp.
    let fx2 = { overrides: [], curves: {} };
    fx2 = { ...fx2, ...SM.scenePatch(fx2, scenes[0], P.similarity, 'interp', 0.6, total) };
    fx2 = { ...fx2, ...SM.scenePatch(fx2, scenes[2], P.similarity, 'interp', 1.0, total) };
    const s1 = CM.patchSettingsWithCurves({ max_face_distance: 0.75 }, fx2.curves, 1).max_face_distance;
    const sMid = CM.patchSettingsWithCurves({ max_face_distance: 0.75 }, fx2.curves, 125).max_face_distance;
    const sEnd = CM.patchSettingsWithCurves({ max_face_distance: 0.75 }, fx2.curves, 280).max_face_distance;
    ok('interp eases from scene to scene', s1 === 0.6 && sEnd === 1.0 && sMid > 0.6 && sMid < 1.0, `${s1} ${sMid} ${sEnd}`);
    const payload = CM.applyCurveValues({ face_distance: 0.75, max_face_distance: 0.75 }, { similarity: 0.9 });
    ok('a similarity curve writes the payload\'s face_distance too', payload.face_distance === 0.9 && payload.max_face_distance === 0.9);

    const o = { id: 'x', start: 1, end: 10, bypass: false, params: { similarity: 0.5, expression_factor: 2, color_mode: 'SOT' }, order: 0 };
    const pp = OV.patchPayload({ face_distance: 0.75 }, o);
    ok('a similarity lock writes face_distance + max_face_distance', pp.face_distance === 0.5 && pp.max_face_distance === 0.5);
    ok('colour / expression locks write their settings keys', pp.stage4_color_mode === 'SOT' && pp.expression_neutral_factor === 2);
    ok('bypass still wins over a similarity lock', OV.patchPayload({}, { ...o, bypass: true }).face_distance === OV.BYPASS_FACE_DISTANCE);
    const bad = OV.normalizeOverrides([{ start: 1, end: 5, params: { color_mode: 'BOGUS', expression_factor: 9 } }], 100)[0];
    ok('an unknown colour mode is dropped, a factor is clamped', bad.params.color_mode === undefined && bad.params.expression_factor === 3);
    ok('the colour modes are the engine\'s CHOICES', OV.STAGE4_COLOR_MODES.join() === 'DFL_MKL,HM_MVGD_CFG,RCT,LAB_Reinhard,SOT,IDT,none');
  }

  // inspector modes
  {
    ok('two inspector overlay toggles', D.INSPECT.map((m) => m.id).join() === 'mask,hud');
    ok('compare lights no overlay toggle', D.inspectOf('compare', 'none') === null);
    ok('swap + mask lights mask, swap + hud lights the HUD', D.inspectOf('swap', 'mask') === 'mask' && D.inspectOf('swap', 'hud') === 'hud');
    ok('swap with no overlay lights no toggle', D.inspectOf('swap', 'none') === null);
    ok('other preview modes light nothing', D.inspectOf('original', 'none') === null);
  }

  }
  {

  const { engineLine, foldEngineLog, matchesFilter, FILTERS } = await import('../src/engine/models/termModel');
  // engine feed
  {
    const tail = (from, to) => Array.from({ length: to - from }, (_, i) => ({ seq: from + i, t: '01:00:00', msg: `line ${from + i}` }));
    const map = new Map();
    ok('a first poll adds every line', foldEngineLog(map, tail(0, 250)) === 250 && map.size === 250);
    ok('the same tail again adds nothing', foldEngineLog(map, tail(0, 250)) === 0 && map.size === 250);
    ok('an overlapping tail adds only the new lines', foldEngineLog(map, tail(100, 350)) === 100 && map.size === 350);
    const capped = new Map();
    foldEngineLog(capped, tail(0, 30), 20);
    const keys = [...capped.keys()];
    ok('past the cap the OLDEST lines go', capped.size === 20 && keys[0] === 'en-10' && keys[19] === 'en-29', `${keys[0]}..${keys[19]}`);
    ok('an empty / missing tail is a no-op', foldEngineLog(new Map(), null) === 0 && foldEngineLog(new Map(), []) === 0);
    ok('a null entry is skipped, not thrown on', foldEngineLog(new Map(), [null, { seq: 1, msg: 'x' }]) === 1);
    const noSeq = new Map();
    foldEngineLog(noSeq, [{ t: '01', msg: 'a' }, { t: '01', msg: 'a' }, { t: '02', msg: 'a' }]);
    ok('lines without seq dedupe by time + text', noSeq.size === 2);

    ok('ERROR level -> error', engineLine({ seq: 1, msg: 'x', level: 'ERROR' }).level === 'error');
    ok('a failure message -> error', engineLine({ seq: 2, msg: 'swap failed on frame 12' }).level === 'error');
    ok('WARNING -> warn', engineLine({ seq: 3, msg: 'slow', level: 'WARNING' }).level === 'warn');
    ok('a throughput line -> perf', engineLine({ seq: 4, msg: '31.4 fps, 18 faces/s' }).level === 'perf');
    ok('a plain line -> info', engineLine({ seq: 5, msg: 'loaded model' }).level === 'info');
    ok('the category becomes the source column', engineLine({ seq: 6, msg: 'x', category: 'PERFORMANCE' }).src === 'performance');
    ok('engine lines are marked engine', engineLine({ seq: 7, msg: 'x' }).origin === 'engine');

    const lines = [
      { origin: 'engine', level: 'info' }, { origin: 'engine', level: 'warn' }, { origin: 'ui', level: 'error' },
      { origin: 'ui', level: 'ok' }, { origin: 'engine', level: 'perf' },
    ];
    const n = (f) => lines.filter((l) => matchesFilter(l, f)).length;
    ok('ALL shows everything', n('ALL') === 5);
    ok('ENGINE / UI partition by origin', n('ENGINE') === 3 && n('UI') === 2);
    ok('WARN / ERROR / PERF pick their level', n('WARN') === 1 && n('ERROR') === 1 && n('PERF') === 1);
    ok('the chips are the six filters', FILTERS.join() === 'ALL,ENGINE,UI,WARN,ERROR,PERF');
  }

  }
  {
  const { twoStepReducer, initialTwoStep, ARM_TIMEOUT_MS, IDLE, ARMED, SUBMITTING, ACK, ERROR } = await import('../src/engine/twoStep');
  const { screenToImage, imageToScreen, fitRect, toBacking, frameSize, RAW_WIDTH } = await import('../src/engine/models/pixelMath');

  const { kindOf, optionsFor } = await import('../src/engine/models/grid');

  const near = (a, b) => Math.abs(a - b) < 1e-9;
  const same = (p, q) => p && q && near(p.x, q.x) && near(p.y, q.y);

  // ---- two-step reducer
  const run = (...acts) => acts.reduce(twoStepReducer, initialTwoStep);
  const armed = run({ type: 'arm', digest: 'a', now: 1000 });
  ok('arming moves IDLE to ARMED with the digest', armed.state === ARMED && armed.digest === 'a');
  ok('a confirm with the armed digest in time commits to SUBMITTING', twoStepReducer(armed, { type: 'confirm', digest: 'a', now: 1500 }).state === SUBMITTING);
  ok('a confirm after the selection changed is stale: IDLE, nothing committed',
    twoStepReducer(armed, { type: 'confirm', digest: 'b', now: 1500 }).state === IDLE);
  ok('a confirm after the timeout is stale: IDLE', twoStepReducer(armed, { type: 'confirm', digest: 'a', now: 1000 + ARM_TIMEOUT_MS + 1 }).state === IDLE);
  ok('a confirm without an arm does nothing', twoStepReducer(initialTwoStep, { type: 'confirm', digest: 'a', now: 1 }).state === IDLE);
  ok('cancel clears an arm', twoStepReducer(armed, { type: 'cancel' }).state === IDLE);
  ok('tick clears an arm only after the timeout', twoStepReducer(armed, { type: 'tick', now: 1001 }).state === ARMED
    && twoStepReducer(armed, { type: 'tick', now: 1000 + ARM_TIMEOUT_MS + 1 }).state === IDLE);
  const submitting = twoStepReducer(armed, { type: 'confirm', digest: 'a', now: 1500 });
  ok('cancel cannot abort a submitting commit', twoStepReducer(submitting, { type: 'cancel' }).state === SUBMITTING);
  ok('arm is ignored while submitting', twoStepReducer(submitting, { type: 'arm', digest: 'c', now: 1600 }).state === SUBMITTING);
  ok('ack only lands from SUBMITTING', twoStepReducer(submitting, { type: 'ack' }).state === ACK && twoStepReducer(armed, { type: 'ack' }).state === ARMED);
  const failed = twoStepReducer(submitting, { type: 'fail', error: 'disk' });
  ok('fail records the error from SUBMITTING', failed.state === ERROR && failed.error === 'disk');
  ok('cancel clears an error', twoStepReducer(failed, { type: 'cancel' }).state === IDLE);

  // ---- pixel math
  const box = { left: 10, top: 20, width: 200, height: 100 };
  ok('the top-left corner of the image is inside', same(screenToImage({ x: 10, y: 20 }, box, 400, 200), { x: 0, y: 0 }));
  ok('the centre maps to the image centre', same(screenToImage({ x: 110, y: 70 }, box, 400, 200), { x: 200, y: 100 }));
  ok('the far edge (x = W) is rejected, not clamped', screenToImage({ x: 210, y: 70 }, box, 400, 200) === null);
  ok('a point left of the image is rejected', screenToImage({ x: 9, y: 70 }, box, 400, 200) === null);
  ok('a non-finite point is rejected', screenToImage({ x: NaN, y: 70 }, box, 400, 200) === null);
  ok('a zero-size box is rejected', screenToImage({ x: 10, y: 20 }, { ...box, width: 0 }, 400, 200) === null);

  // rot 90 clockwise: original top-left goes to the top-right of the screen
  // displayed box of a 400x200 image turned a quarter: 200 wide, 400 tall
  const rot90Box = { left: 0, top: 0, width: 200, height: 400 };
  ok('rot 90: the screen top-right pixel is the original top-left pixel', same(screenToImage({ x: 199.5, y: 0.5 }, rot90Box, 400, 200, 90), { x: 0.5, y: 0.5 }));
  ok('rot 90: the screen top-left pixel is the original bottom-left pixel', same(screenToImage({ x: 0.5, y: 0.5 }, rot90Box, 400, 200, 90), { x: 0.5, y: 199.5 }));
  for (const rot of [0, 90, 180, 270]) {
    const w = rot === 90 || rot === 270 ? 200 : 400;
    const h = rot === 90 || rot === 270 ? 400 : 200;
    const b = { left: 3, top: 7, width: w, height: h };
    const s = { x: 123.5, y: 45.25 };
    const back = screenToImage(imageToScreen(s, b, 400, 200, rot), b, 400, 200, rot);
    ok(`rot ${rot}: image -> screen -> image round-trips`, same(back, s));
  }

  // fit (letterbox): a 400x200 image in a 300x300 box is 300x150 centred vertically
  const fit = fitRect(400, 200, 0, 300, 300);
  ok('fit keeps aspect and centres', fit && near(fit.width, 300) && near(fit.height, 150) && near(fit.top, 75) && near(fit.left, 0));
  const fitR = fitRect(400, 200, 90, 300, 300);
  ok('fit swaps dimensions for a quarter turn', fitR && near(fitR.width, 150) && near(fitR.height, 300));
  ok('fit rejects a zero box', fitRect(400, 200, 0, 0, 300) === null);

  // crop: the visible half of the width (x in [0.5, 1])
  const cropRight = { x: 0.5, y: 0, w: 0.5, h: 1 };
  ok('crop: the visible left-middle maps to the image centre-height', same(screenToImage({ x: 10, y: 70 }, box, 400, 200, 0, cropRight), { x: 200, y: 100 }));
  ok('crop: the part of the image outside the crop is rejected', imageToScreen({ x: 10, y: 10 }, box, 400, 200, 0, cropRight) === null);

  // DPR applied once
  const css = { x: 50, y: 30 };
  ok('DPR scales a CSS point exactly once', same(toBacking(css, 2), { x: 100, y: 60 }));
  ok('DPR of 1 is the identity', same(toBacking(css, 1), css));
  ok('a bad DPR is rejected', toBacking(css, 0) === null && toBacking(css, NaN) === null);

  const long = run({ type: 'arm', digest: 'a', now: 0, ttl: 60_000 });
  ok('an arm with its own time limit keeps it, for the tick and for the confirm',
    twoStepReducer(long, { type: 'tick', now: ARM_TIMEOUT_MS + 1 }).state === ARMED && twoStepReducer(long, { type: 'confirm', digest: 'a', now: 59_999 }).state === SUBMITTING
    && twoStepReducer(long, { type: 'confirm', digest: 'a', now: 60_001 }).state === IDLE);

  // checkerboard: every cell centre lands on its own cell, also when the box is fractional and the picture is zoomed
  const cells = [];
  for (let j = 0; j < 9; j += 1) for (let i = 0; i < 16; i += 1) cells.push([i, j]);
  for (const [zoom, left, top] of [[1, 0, 0], [0.33, 10.5, 7.25], [3.7, -913.4, -222.8]]) {
    const b = { left, top, width: 1920 * zoom, height: 1080 * zoom };
    ok(`checkerboard at zoom ${zoom}: every press lands on the cell under it`, cells.every(([i, j]) => {
      const p = screenToImage({ x: left + (i + 0.5) * 120 * zoom, y: top + (j + 0.5) * 120 * zoom }, b, 1920, 1080);
      return p && Math.floor(p.x / 120) === i && Math.floor(p.y / 120) === j;
    }));
  }
  for (const dpr of [1.25, 1.5, 2.625]) ok(`fractional DPR ${dpr} is applied once`, same(toBacking({ x: 8, y: 16 }, dpr), { x: 8 * dpr, y: 16 * dpr }));

  // a raw frame is sent at most RAW_WIDTH wide; what is drawn on it is saved in the pixels of the whole frame
  const size = (w, h, media) => { const r = frameSize(w, h, media); return `${r.w}x${r.h}`; };
  ok('a reduced 4K frame reports the clip\'s own size', size(RAW_WIDTH, 720, { width: 3840, height: 2160 }) === '3840x2160');
  ok('a phone clip stored lying down is measured upright', size(RAW_WIDTH, 2276, { width: 3840, height: 2160 }) === '2160x3840');
  ok('odd heights survive the server\'s rounding', size(RAW_WIDTH, 533, { width: 4096, height: 1706 }) === '4096x1706');
  ok('a picture that is not reduced keeps its size', size(1920, 1080, { width: 1920, height: 1080 }) === '1920x1080' && size(RAW_WIDTH, 720, { width: 1280, height: 720 }) === '1280x720');
  ok('another shape, or no known size, changes nothing', size(RAW_WIDTH, 720, { width: 3840, height: 1600 }) === '1280x720' && size(RAW_WIDTH, 720, {}) === '1280x720');

  ok('the Stages grid is the engine\'s own four pictures, with nothing to configure', optionsFor(kindOf('stages'), {}).join() === 'original,swap,restore,final' && kindOf('stages').key === null);

  }
}
