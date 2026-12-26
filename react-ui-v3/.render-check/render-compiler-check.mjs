// Gate: dist/compiler-report.json (produced by `ROOP_COMPILER_REPORT=1 npm run build`) must exist,
// be newer than src/, cover at least 50 compiled functions, and have coverage > 0.95.
// Prints every failure with its file, function name, kind, and reason.
//
// Usage: node .render-check/render-compiler-check.mjs [--root <dir>]
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { extname, join } from 'node:path';
import process from 'node:process';
import { parseRootArg, UI_ROOT } from './helpers.mjs';

const MIN_FUNCTIONS = 50;
const MIN_COVERAGE_EXCLUSIVE = 0.95;

function newestSourceMtime(dir) {
  if (!existsSync(dir)) return 0;
  let newest = 0;
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, entry.name);
    if (entry.isDirectory()) {
      newest = Math.max(newest, newestSourceMtime(p));
    } else if (['.ts', '.tsx'].includes(extname(entry.name).toLowerCase())) {
      newest = Math.max(newest, statSync(p).mtimeMs);
    }
  }
  return newest;
}

const root = parseRootArg(process.argv.slice(2), UI_ROOT);
const reportPath = join(root, 'dist', 'compiler-report.json');
const srcDir = join(root, 'src');

const errors = [];

if (!existsSync(reportPath)) {
  console.error(`FAIL compiler-report: missing ${reportPath}. Run ROOP_COMPILER_REPORT=1 npm run build.`);
  process.exit(1);
}

let report;
try {
  report = JSON.parse(readFileSync(reportPath, 'utf8'));
} catch (err) {
  console.error(`FAIL compiler-report: invalid JSON in ${reportPath}: ${err.message}`);
  process.exit(1);
}

const reportMtime = statSync(reportPath).mtimeMs;
const srcMtime = newestSourceMtime(srcDir);
if (srcMtime > reportMtime) {
  errors.push(`Stale report: src/ has files newer than dist/compiler-report.json (${new Date(srcMtime).toISOString()} > ${new Date(reportMtime).toISOString()}). Re-run ROOP_COMPILER_REPORT=1 npm run build.`);
}

const compiled = Number(report?.compiled);
const total = Number(report?.total);
const coverage = Number(report?.coverage);
const failures = Array.isArray(report?.failures) ? report.failures : [];

if (!Number.isFinite(compiled) || !Number.isFinite(total) || !Number.isFinite(coverage)) {
  errors.push('Report is missing numeric compiled/total/coverage fields.');
} else {
  if (total < MIN_FUNCTIONS) {
    errors.push(`Too few compiled functions: total=${total} (must be >= ${MIN_FUNCTIONS}).`);
  }
  if (coverage <= MIN_COVERAGE_EXCLUSIVE) {
    errors.push(`Coverage too low: coverage=${coverage.toFixed(4)} (${compiled}/${total}; must be > ${MIN_COVERAGE_EXCLUSIVE}).`);
  }
}

if (failures.length > 0) {
  console.error(`Compiler skipped/failed ${failures.length} function(s):`);
  for (const f of failures) {
    const file = f?.file ?? '(unknown file)';
    const name = f?.name ?? '(anonymous)';
    const kind = f?.kind ?? 'Unknown';
    const reason = f?.reason ?? 'no reason recorded';
    console.error(`  [${kind}] ${file} :: ${name} — ${reason}`);
  }
}

if (errors.length > 0) {
  console.error('FAIL render-compiler-check:');
  for (const e of errors) console.error(`  ${e}`);
  process.exit(1);
}

console.log(`PASS render-compiler-check: ${compiled}/${total} (${(coverage * 100).toFixed(2)}%) compiled, 0 stale sources, ${failures.length} failure(s).`);
