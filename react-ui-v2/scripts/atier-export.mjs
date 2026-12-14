// Writes src/engine/atier/controls.generated.json from src/engine/atier/controls.ts (Stage 6).
//
// The JSON is what app/tests/test_stage6_atier_controls.py reads to round-trip every A-tier control through the
// real /api/settings handlers. `--check` exits 1 when the JSON is stale (CI / pre-commit).
//
//   node scripts/atier-export.mjs           write
//   node scripts/atier-export.mjs --check   verify only
import { readFileSync, writeFileSync, mkdtempSync, rmSync } from 'node:fs';
import { createRequire } from 'node:module';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const root = resolve(here, '..');
const SRC = join(root, 'src', 'engine', 'atier', 'controls.ts');
const OUT = join(root, 'src', 'engine', 'atier', 'controls.generated.json');

/** The registry module, transpiled with the repo's TypeScript (no type check here: `npm run typecheck` does that). */
export async function loadRegistry() {
  const require = createRequire(join(root, '..', 'package.json'));
  const ts = require('typescript');
  const js = ts.transpileModule(readFileSync(SRC, 'utf8'), {
    compilerOptions: { module: ts.ModuleKind.ESNext, target: ts.ScriptTarget.ES2022 },
  }).outputText;
  const dir = mkdtempSync(join(tmpdir(), 'atier-'));
  const file = join(dir, 'controls.mjs');
  writeFileSync(file, js);
  try {
    return await import(pathToFileURL(file).href);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
}

export function serialise(mod) {
  const fields = mod.FIELDS.map((f) => {
    const o = { key: f.key, kind: f.kind, section: f.section, gate: f.gate, label: f.label, reads: f.reads, fallback: f.fallback };
    if (f.kind === 'slider') Object.assign(o, { min: f.min, max: f.max, step: f.step, integer: !!f.integer });
    if (f.kind === 'switch' && f.on !== undefined) Object.assign(o, { on: f.on, off: f.off });
    if (f.kind === 'select') Object.assign(o, { options: f.options.map((x) => x.value), metaList: f.metaList ?? null });
    return o;
  });
  const presets = mod.ATIER_PRESETS.map((p) => ({ id: p.id, name: p.name, patch: p.patch }));
  return `${JSON.stringify({ generatedFrom: 'react-ui-v2/src/engine/atier/controls.ts', fields, presets }, null, 2)}\n`;
}

const isMain = process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const text = serialise(await loadRegistry());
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
    console.log(`wrote ${OUT}`);
  }
}
