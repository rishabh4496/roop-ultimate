/**
 * Stage 6 logic, plain node through Vite's resolver:
 *
 *   node .render-check/run-module.mjs render-stage6.mjs
 *
 *   * the A-tier registry (engine/atier/controls.ts): gates, switch mapping, the hysteresis repair, presets;
 *   * Scene Parameter Keyframe Markers (studio/SceneMarkers.jsx): scenes from cuts, Lock = a scene override,
 *     Interp = a curve key at the scene start, the two exclusive per parameter, Clip clears both;
 *   * what a render and a preview get from them (engine/payload.js plan + settingsAtFrame): the similarity
 *     override writes BOTH max_face_distance and the payload's face_distance, a bypass still wins;
 *   * the inspector bar's mode switch (studio/preview/Diagnostics.jsx).
 */
let failures = 0;
const ok = (name, cond, detail = '') => {
  if (cond) { console.log(`  PASS  ${name}`); return; }
  failures += 1;
  console.log(`  FAIL  ${name}${detail ? `\n          ${detail}` : ''}`);
};

const mem = new Map();
globalThis.window = globalThis.window || globalThis;
globalThis.localStorage = {
  getItem: (k) => (mem.has(k) ? mem.get(k) : null),
  setItem: (k, v) => mem.set(k, String(v)),
  removeItem: (k) => mem.delete(k),
};
window.localStorage = globalThis.localStorage;
window.location = window.location || { origin: 'http://127.0.0.1', host: '127.0.0.1', search: '', pathname: '/v2/' };
window.matchMedia = () => ({ matches: false, addEventListener() {}, removeEventListener() {} });

const A = await import('../src/engine/atier/controls.ts');
const SM = await import('../src/studio/SceneMarkers.jsx');
const OV = await import('@engine/components/faceswap/timeline/overrides.js');
const CM = await import('@engine/components/faceswap/curves/curveModel.js');
const D = await import('../src/studio/preview/Diagnostics.jsx');

console.log('── tracking readout ────────────────────────────────────────');
{
  const { trackingRows } = await import('../src/studio/panels/RunMonitor.jsx');
  const set = { tracking_engine: 'samurai_sentry_tapnext', tracking_speed_mode: 'adaptive_fast' };
  const text = (d) => trackingRows(d).map((r) => r.join(': ')).join('; ');
  ok('before the stage is done only the settings are shown', text({ settings: set, job: null }) === 'Tracker: samurai_sentry_tapnext · adaptive_fast');
  ok('classic claims no lock', text({ settings: { tracking_engine: 'classic' }, job: { lock: 'on' } }) === 'Tracker: classic');
  const failed = text({ settings: set, job: { lock: 'failed', people: 'failed', points: 'off' } });
  ok('a part that failed or did not run says so', failed.includes('SAM 2 failed') && failed.includes('did not run') && failed.includes('stay as tracked'), failed);
  const head = (geometry, more = {}) => text({ settings: set, job: { lock: 'on', geometry, ...more } });
  ok('a missing or broken 3D head says that 2D was used', head('missing').includes('2D Classic was used') && head('failed').includes('2D Classic was used'));
  ok('a working one says on how many faces', head('on', { heads: 1200 }).includes('3D head: on: 1,200 faces') && !text({ settings: set, job: { lock: 'on' } }).includes('3D head'));
}

console.log('── A-tier registry ─────────────────────────────────────────');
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

console.log('── scene keyframe markers ──────────────────────────────────');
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

console.log('── inspector modes ─────────────────────────────────────────');
{
  ok('four inspector modes', D.INSPECT.map((m) => m.id).join() === 'final,wipe,mask,hud');
  ok('compare lights wipe', D.inspectOf('compare', 'none') === 'wipe');
  ok('swap + mask lights mask, swap + hud lights the HUD', D.inspectOf('swap', 'mask') === 'mask' && D.inspectOf('swap', 'hud') === 'hud');
  ok('swap with no overlay is the final output', D.inspectOf('swap', 'none') === 'final');
  ok('other preview modes light nothing', D.inspectOf('original', 'none') === null);
}

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
