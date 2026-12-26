// Writes src/engine/atier/controls.generated.json from src/engine/atier/controls.ts: the plain list of the fine-tune
// controls, for checks that cannot run TypeScript. `--check` exits 1 when it is stale, or when a control names a setting
// app/settings.schema.json does not have.
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { runnerImport } from 'vite';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const OUT = join(root, 'src', 'engine', 'atier', 'controls.generated.json');
const { ATIER_PRESETS, FIELDS } = (await runnerImport(join(root, 'src', 'engine', 'atier', 'controls.ts'), { configFile: false, logLevel: 'error' })).module;
const { settings } = JSON.parse(readFileSync(join(root, '..', 'app', 'settings.schema.json'), 'utf8'));

const fields = FIELDS.map((f) => {
  const o = { key: f.key, kind: f.kind, section: f.section, gate: f.gate, label: f.label, reads: f.reads, fallback: f.fallback };
  if (f.kind === 'slider') Object.assign(o, { min: f.min, max: f.max, step: f.step, integer: !!f.integer });
  if (f.kind === 'switch' && f.on !== undefined) Object.assign(o, { on: f.on, off: f.off });
  if (f.kind === 'select') Object.assign(o, { options: f.options.map((x) => x.value), metaList: f.metaList ?? null });
  return o;
});
const presets = ATIER_PRESETS.map((p) => ({ id: p.id, name: p.name, patch: p.patch }));
const unknown = [...new Set([...fields.map((f) => f.key), ...presets.flatMap((p) => Object.keys(p.patch))])].filter((key) => !(key in settings));
if (unknown.length) {
  console.error(`controls.ts names settings the engine does not have: ${unknown.join(', ')}`);
  process.exit(1);
}
const text = `${JSON.stringify({ generatedFrom: 'react-ui-v3/src/engine/atier/controls.ts', fields, presets }, null, 2)}\n`;

if (process.argv.includes('--check')) {
  let current = '';
  try { current = readFileSync(OUT, 'utf8'); } catch { /* missing */ }
  if (current.replace(/\r\n/g, '\n') !== text) {
    console.error('controls.generated.json is stale: run `npm run atier:export` and commit it.');
    process.exit(1);
  }
  console.log('controls.generated.json is current.');
} else {
  writeFileSync(OUT, text);
  console.log(`wrote ${OUT} (${fields.length} controls)`);
}
