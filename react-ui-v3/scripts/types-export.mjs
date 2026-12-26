// Writes src/engine/types.generated.ts (SwapPipelineConfig) from app/settings.schema.json, the engine's
// generated list of settings. `--check` exits 1 when the file is stale.
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const SCHEMA = join(root, '..', 'app', 'settings.schema.json');
const OUT = join(root, 'src', 'engine', 'types.generated.ts');
const TS = { float: 'number', int: 'number', str: 'string', bool: 'boolean', dict: 'Record<string, unknown>', list: 'unknown[]' };

const { settings } = JSON.parse(readFileSync(SCHEMA, 'utf8'));
const lines = Object.entries(settings).map(([key, s]) => `  ${/^[A-Za-z_$][\w$]*$/.test(key) ? key : JSON.stringify(key)}: ${TS[s.type] || 'unknown'};`);
const text = `// GENERATED from app/settings.schema.json by scripts/types-export.mjs (npm run types:export). Do not edit.

export interface SwapPipelineConfig {
${lines.join('\n')}
}
`;

if (process.argv.includes('--check')) {
  let current = '';
  try { current = readFileSync(OUT, 'utf8'); } catch { /* missing */ }
  if (current.replace(/\r\n/g, '\n') !== text) {
    console.error('types.generated.ts is stale: run `npm run types:export` and commit it.');
    process.exit(1);
  }
  console.log('types.generated.ts is current.');
} else {
  writeFileSync(OUT, text);
  console.log(`wrote ${OUT} (${lines.length} settings)`);
}
