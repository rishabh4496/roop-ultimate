/**
 * P5E pure logic, plain node through Vite's resolver:
 *
 *   node .render-check/run-module.mjs render-model-center.mjs
 *
 *   * the Model Center capability join (screens/modelCapability.js): blocked files, selection, readiness;
 *   * the Render Observatory numbers (screens/observatory.js): a ratio only from valid counters, ETA only
 *     from a positive rate, elapsed from the backend's started_at.
 */
import { joinCapabilities } from '../src/screens/modelCapability.js';
import { frameRatio, etaSeconds, elapsedSeconds } from '../src/screens/observatory.js';

let failures = 0;
const ok = (name, cond, detail = '') => {
  if (cond) { console.log(`  PASS  ${name}`); return; }
  failures += 1;
  console.log(`  FAIL  ${name}${detail ? `\n          ${detail}` : ''}`);
};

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

console.log('── capability join ─────────────────────────────────────────');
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
  ok('no selection shows null, not a guess', cap.families[0].selected === null);
}
{
  const cap = joinCapabilities({ meta, integrity: { phase: 'unavailable', files: [] } });
  ok('an unanswered engine is unchecked, never ready', cap.checked === false && cap.ready === false);
  ok('no integrity at all is unchecked', joinCapabilities({ meta }).checked === false);
}

console.log('── render observatory ──────────────────────────────────────');
{
  ok('a ratio from valid counters', frameRatio({ done: 30, total: 120 }) === 0.25);
  ok('a zero total is unknown', frameRatio({ done: 0, total: 0 }) === null);
  ok('done above total is unknown', frameRatio({ done: 5, total: 4 }) === null);
  ok('a fractional count is unknown', frameRatio({ done: 1.5, total: 4 }) === null);
  ok('a missing counter is unknown', frameRatio({}) === null);
  ok('ETA from a positive rate', etaSeconds(100, 4) === 25);
  ok('ETA without a rate is unknown', etaSeconds(100, 0) === null && etaSeconds(0, 4) === null);
  ok('elapsed from the backend start epoch', elapsedSeconds(1000, 1005000) === 5);
  ok('elapsed without a start is unknown', elapsedSeconds(0, 1005000) === null);
}

console.log(failures ? `\n${failures} FAILED` : '\nall passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
