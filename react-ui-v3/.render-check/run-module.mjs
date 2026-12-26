/**
 * Runner for unit checks (.render-check/unit-*.ts) through Vite's ssrLoadModule so
 * aliases (@engine, @state, @viewport, @motion3d, @desktop) and TS resolve identically
 * to the production build.
 *
 * Each unit module must `export default async function () { ... }` (throwing on failure).
 *
 * Usage:
 *   node .render-check/run-module.mjs --all
 *   node .render-check/run-module.mjs unit-engine.ts [unit-timeline.ts ...]
 *   node .render-check/run-module.mjs --dir <folder> --all
 */
import { createServer } from 'vite';
import { existsSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, isAbsolute, join, resolve } from 'node:path';
import process from 'node:process';

const here = dirname(fileURLToPath(import.meta.url));
const uiRoot = resolve(here, '..');

function parseArgs(argv) {
  let dir = here;
  let all = false;
  const names = [];
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--all') all = true;
    else if (arg === '--dir' && argv[i + 1]) dir = resolve(argv[++i]);
    else names.push(arg);
  }
  return { dir, all, names };
}

function collectFiles(dir, all, names) {
  if (!existsSync(dir)) return [];
  if (all) {
    return readdirSync(dir)
      .filter((f) => /^unit-.*\.ts$/.test(f))
      .sort()
      .map((f) => join(dir, f));
  }
  return names
    .map((n) => (isAbsolute(n) ? n : resolve(dir, n)))
    .filter((p) => existsSync(p));
}

const { dir, all, names } = parseArgs(process.argv.slice(2));
if (!all && names.length === 0) {
  console.error('usage: node .render-check/run-module.mjs --all | <unit-*.ts ...>');
  process.exit(2);
}

const files = collectFiles(dir, all, names);
if (files.length === 0) {
  console.error(`No matching unit check files found in ${dir}.`);
  process.exit(1);
}

const server = await createServer({
  root: uiRoot,
  configFile: join(uiRoot, 'vite.config.ts'),
  server: { middlewareMode: true, hmr: false, fs: { allow: [uiRoot, resolve(uiRoot, '../react-ui/src'), resolve(uiRoot, '../app/settings.schema.json'), dir] } },
  appType: 'custom',
  logLevel: 'error',
});

let failed = 0;
try {
  for (const file of files) {
    const label = file;
    try {
      const mod = await server.ssrLoadModule(file);
      if (typeof mod?.default !== 'function') {
        throw new Error(`${label} must export a default async function`);
      }
      await mod.default();
      console.log(`PASS ${label}`);
    } catch (err) {
      failed += 1;
      console.error(`FAIL ${label}`);
      console.error(err);
    }
  }
} finally {
  await server.close();
}

console.log(`Unit checks: ${files.length - failed} passed, ${failed} failed (of ${files.length}).`);
process.exit(failed === 0 ? 0 : 1);
