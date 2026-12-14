// Offline guard for React UI 2.0: no external URL may be loaded by the UI (fonts, scripts, styles, images,
// fetches). Scans both the sources and the production bundle. Settings' compatibility
// check calls the same-origin /api/update/check, so it needs no browser URL exception.
//
//   npm run build && npm run verify:offline
//
// Allowed, because nothing is fetched from them:
//   - XML namespace identifiers (http://www.w3.org/2000/svg, .../1999/xlink, .../XML/1998/namespace, MathML),
//   - React's production error text ("https://react.dev/errors/<n>"), a string in a thrown message,
//   - a `/*! ... */` licence banner in built CSS (Tailwind's names its home page); only the banner is skipped.
// Anything else fails with file and URL. Run `npm run build` first to also check the bundle.
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, extname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const ALLOWED = [
  /^http:\/\/www\.w3\.org\/2000\/svg$/,
  /^http:\/\/www\.w3\.org\/1999\/xlink$/,
  /^http:\/\/www\.w3\.org\/XML\/1998\/namespace$/,
  /^http:\/\/www\.w3\.org\/1998\/Math\/MathML$/,
  /^http:\/\/www\.w3\.org\/1999\/xhtml$/,
  /^https:\/\/react\.dev\/errors\/?$/,
];
const TEXT = new Set(['.js', '.jsx', '.ts', '.tsx', '.mjs', '.css', '.html', '.svg', '.json', '.webmanifest']);
const URL_RE = /\bhttps?:\/\/[^\s"'`()<>\\]+|\/\/(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?[^\s"'`)<>\\]*/gi;
// A protocol-relative match is only a URL where it is used as one (src= / href= / url( / import / fetch).
const RELATIVE_USE = /(?:src|href|url\(|import|from|fetch\()\s*=?\s*["'`(]?\s*$/i;

function* walk(dir) {
  if (!existsSync(dir)) return;
  for (const name of readdirSync(dir)) {
    if (name === 'node_modules') continue;
    const p = join(dir, name);
    if (statSync(p).isDirectory()) yield* walk(p);
    else if (TEXT.has(extname(p).toLowerCase())) yield p;
  }
}

const dist = join(root, 'dist');
const bundle = [...walk(dist)];
if (!existsSync(join(dist, 'index.html')) || !['.js', '.css'].every((ext) => bundle.some((file) => extname(file) === ext))) {
  console.error('The production bundle is incomplete. Run npm run build before auditing offline assets.');
  process.exit(1);
}
const files = [...walk(join(root, 'src')), ...walk(join(root, 'public')), join(root, 'index.html'), ...bundle];
const builtCss = new Set(bundle.filter((file) => extname(file) === '.css'));
const bad = [];
for (const file of files) {
  let text = readFileSync(file, 'utf8');
  if (builtCss.has(file)) text = text.replace(/\/\*![\s\S]*?\*\//g, '');
  for (const m of text.matchAll(URL_RE)) {
    const url = m[0].replace(/[.,;]+$/, '');
    if (url.startsWith('//')) {
      const before = text.slice(Math.max(0, m.index - 12), m.index);
      if (!RELATIVE_USE.test(before)) continue;   // a `//` comment or a path, not a protocol-relative URL
    }
    if (ALLOWED.some((re) => re.test(url))) continue;
    bad.push(`${relative(root, file)}: ${url}`);
  }
}
console.log(`verify:offline scanned ${files.length} files, including ${bundle.length} in dist/.`);
if (bad.length) {
  console.error(`${bad.length} external URL(s) found:\n  ${[...new Set(bad)].join('\n  ')}`);
  process.exit(1);
}
console.log('No external URL is referenced: the UI loads only from its own origin.');
