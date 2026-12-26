// Offline & chunk-isolation guard for React UI 3.0.
//
// Checks:
//   1. No external (non-loopback) URL anywhere in src/, public/, index.html, or dist/
//      (html, js, mjs, css, workers, svg, json, webmanifest, including three.js output).
//      Comments are stripped accurately (never stripping string literals). An explicit
//      ALLOWLIST with a documented reason per entry covers XML namespaces, React error
//      text, and loopback backend defaults.
//   2. Local fonts for Archivo, Geist, and JetBrains Mono are bundled as .woff2 under
//      dist/assets/ and every CSS font url() resolves to a real file in dist/.
//   3. All assets referenced in dist/index.html and dist/**/*.css live under /v3/ (or data:).
//   4. A separate three-3d chunk exists in dist/assets/.
//   5. Neither three-3d nor any chunk that statically imports it is statically reachable
//      from dist/index.html (follows <script type="module">, <link rel="modulepreload">,
//      and static import/export-from edges, NOT dynamic import()).
//   6. If desktop-tauri/src-tauri/tauri.conf.json exists (or --tauri-conf is given),
//      its CSP allows no non-loopback host or wildcard.
//
// Usage:
//   node scripts/verify-offline.mjs [--root <dir>] [--tauri-conf <path>]
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, extname, join, posix, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const defaultRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');

function parseArgs(argv) {
  let root = defaultRoot;
  let tauriConf = null;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--root' && argv[i + 1]) {
      root = resolve(argv[++i]);
    } else if (arg === '--tauri-conf' && argv[i + 1]) {
      tauriConf = resolve(argv[++i]);
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  if (!tauriConf) {
    tauriConf = resolve(root, '..', 'desktop-tauri', 'src-tauri', 'tauri.conf.json');
  }
  return { root, tauriConf };
}

// Explicit allowlist: every entry explains why it can never cause a network request.
const ALLOWLIST = [
  {
    pattern: /^http:\/\/www\.w3\.org\/2000\/svg$/,
    reason: 'SVG XML namespace URI identifier, never fetched',
  },
  {
    pattern: /^http:\/\/www\.w3\.org\/1999\/xlink$/,
    reason: 'XLink XML namespace URI identifier, never fetched',
  },
  {
    pattern: /^http:\/\/www\.w3\.org\/XML\/1998\/namespace$/,
    reason: 'XML namespace URI identifier, never fetched',
  },
  {
    pattern: /^http:\/\/www\.w3\.org\/1998\/Math\/MathML$/,
    reason: 'MathML XML namespace URI identifier, never fetched',
  },
  {
    pattern: /^http:\/\/www\.w3\.org\/1999\/xhtml$/,
    reason: 'XHTML XML namespace URI identifier (used by DOM createElementNS in Three.js/React), never fetched',
  },
  {
    pattern: /^https:\/\/react\.dev\/errors\/?(?:\?\S*)?$/,
    reason: 'React production error text URL inside a thrown Error message, never fetched',
  },
  {
    pattern: /^https?:\/\/(?:127\.0\.0\.1|localhost)(?::\d+)?(?:\/[^\s"'`()<>\\]*)?$/i,
    reason: 'Loopback local backend address; never leaves this machine',
  },
  {
    pattern: /^wss?:\/\/(?:127\.0\.0\.1|localhost)(?::\d+)?(?:\/[^\s"'`()<>\\]*)?$/i,
    reason: 'Loopback local WebSocket backend address; never leaves this machine',
  },
];

const TEXT_EXTS = new Set(['.js', '.jsx', '.ts', '.tsx', '.mjs', '.css', '.html', '.svg', '.json', '.webmanifest']);
const REQUIRED_FONT_FAMILIES = ['archivo', 'geist', 'jetbrains-mono'];
const PREFIX = '/v3/';

const URL_RE = /\b(?:https?|wss?):\/\/[^\s"'`()<>\\,;]+|\/\/(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?[^\s"'`()<>\\,;]*/gi;
const PROTOCOL_RELATIVE_CTX = /(?:src|href|srcset|poster|action|url\(|import|from|fetch\(|new\s+URL\(|new\s+Worker\()\s*=?\s*["'`(]?\s*$/i;

function* walk(dir) {
  if (!existsSync(dir)) return;
  for (const name of readdirSync(dir)) {
    if (name === 'node_modules') continue;
    const p = join(dir, name);
    const st = statSync(p);
    if (st.isDirectory()) yield* walk(p);
    else if (TEXT_EXTS.has(extname(p).toLowerCase())) yield p;
  }
}

/**
 * Strip CSS comments (`/* ... *\/`) while preserving quoted strings.
 */
function stripCssComments(text) {
  let out = '';
  let i = 0;
  let quote = null;
  while (i < text.length) {
    const ch = text[i];
    const next = text[i + 1];
    if (quote) {
      out += ch;
      if (ch === '\\' && i + 1 < text.length) {
        out += text[++i];
      } else if (ch === quote) {
        quote = null;
      }
      i += 1;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
      out += ch;
      i += 1;
    } else if (ch === '/' && next === '*') {
      const end = text.indexOf('*/', i + 2);
      if (end === -1) break;
      out += ' ';
      i = end + 2;
    } else {
      out += ch;
      i += 1;
    }
  }
  return out;
}

/**
 * Strip JS comments (`// ...` and `/* ... *\/`) while preserving string and template literals.
 * Note: regex literals that contain `//` are handled by checking preceding non-whitespace char.
 */
function stripJsComments(text) {
  let out = '';
  let i = 0;
  let mode = 'code'; // 'code' | 'single' | 'double' | 'template' | 'regex'
  let lastSig = '';
  while (i < text.length) {
    const ch = text[i];
    const next = text[i + 1];
    if (mode === 'code') {
      if (ch === '/' && next === '/') {
        // Avoid treating `://` inside unstripped weird contexts as comment start; we're in code mode.
        while (i < text.length && text[i] !== '\n') i += 1;
        out += '\n';
        continue;
      }
      if (ch === '/' && next === '*') {
        const end = text.indexOf('*/', i + 2);
        if (end === -1) break;
        out += ' ';
        i = end + 2;
        continue;
      }
      if (ch === "'") { mode = 'single'; out += ch; i += 1; continue; }
      if (ch === '"') { mode = 'double'; out += ch; i += 1; continue; }
      if (ch === '`') { mode = 'template'; out += ch; i += 1; continue; }
      if (ch === '/' && (lastSig === '' || '=(:,[!&|?;{}~+-*%^<>'.includes(lastSig))) {
        mode = 'regex';
        out += ch;
        i += 1;
        continue;
      }
      if (!/\s/.test(ch)) lastSig = ch;
      out += ch;
      i += 1;
    } else if (mode === 'single' || mode === 'double') {
      const q = mode === 'single' ? "'" : '"';
      out += ch;
      if (ch === '\\' && i + 1 < text.length) {
        out += text[++i];
      } else if (ch === q) {
        mode = 'code';
        lastSig = 's';
      }
      i += 1;
    } else if (mode === 'template') {
      out += ch;
      if (ch === '\\' && i + 1 < text.length) {
        out += text[++i];
      } else if (ch === '`') {
        mode = 'code';
        lastSig = 's';
      }
      i += 1;
    } else if (mode === 'regex') {
      out += ch;
      if (ch === '\\' && i + 1 < text.length) {
        out += text[++i];
      } else if (ch === '/') {
        mode = 'code';
        lastSig = 'r';
      } else if (ch === '\n') {
        mode = 'code';
      }
      i += 1;
    }
  }
  return out;
}

function stripCommentsForExt(text, ext) {
  if (ext === '.css') return stripCssComments(text);
  if (ext === '.js' || ext === '.mjs' || ext === '.ts' || ext === '.tsx' || ext === '.jsx') return stripJsComments(text);
  if (ext === '.html' || ext === '.svg') return text.replace(/<!--[\s\S]*?-->/g, ' ');
  return text;
}

function isAllowedUrl(url) {
  return ALLOWLIST.some((entry) => entry.pattern.test(url));
}

function checkExternalUrls(root, files, errors) {
  for (const file of files) {
    const ext = extname(file).toLowerCase();
    const raw = readFileSync(file, 'utf8');
    const text = stripCommentsForExt(raw, ext);
    const seen = new Set();
    for (const m of text.matchAll(URL_RE)) {
      const url = m[0].replace(/[.,;:]+$/, '');
      if (url.startsWith('//')) {
        const before = text.slice(Math.max(0, (m.index ?? 0) - 24), m.index ?? 0);
        if (!PROTOCOL_RELATIVE_CTX.test(before)) continue;
      }
      if (url === 'http://' || url === 'https://' || url === 'ws://' || url === 'wss://') continue;
      if (isAllowedUrl(url)) continue;
      const key = `${relative(root, file)}: ${url}`;
      if (!seen.has(key)) {
        seen.add(key);
        errors.push(`[external-url] ${key}`);
      }
    }
  }
}

function resolveDistAsset(dist, href) {
  const clean = href.split('#')[0].split('?')[0];
  if (!clean.startsWith(PREFIX)) return null;
  const rel = clean.slice(PREFIX.length);
  const abs = resolve(dist, rel);
  // Prevent escaping dist/ via ..
  if (!abs.startsWith(resolve(dist))) return null;
  return abs;
}

function checkIndexAndCssAssets(dist, htmlPath, cssFiles, errors) {
  const html = stripCommentsForExt(readFileSync(htmlPath, 'utf8'), '.html');
  const attrRe = /<(script|link|img|source|audio|video|iframe)\b[^>]*?\b(src|href)\s*=\s*["']([^"']+)["']/gi;
  for (const m of html.matchAll(attrRe)) {
    const tag = m[1].toLowerCase();
    const attr = m[2].toLowerCase();
    const val = m[3].trim();
    if (!val || val.startsWith('data:') || val.startsWith('#')) continue;
    if (tag === 'link' && !val.startsWith(PREFIX)) {
      errors.push(`[asset-prefix] dist/index.html <link ${attr}="${val}"> is not under ${PREFIX}`);
      continue;
    }
    if (!val.startsWith(PREFIX)) {
      errors.push(`[asset-prefix] dist/index.html <${tag} ${attr}="${val}"> is not under ${PREFIX}`);
      continue;
    }
    const target = resolveDistAsset(dist, val);
    if (!target || !existsSync(target)) {
      errors.push(`[missing-asset] dist/index.html <${tag} ${attr}="${val}"> does not exist in dist/`);
    }
  }

  for (const cssFile of cssFiles) {
    const css = stripCssComments(readFileSync(cssFile, 'utf8'));
    const relCss = relative(dist, cssFile).replaceAll('\\', '/');
    const urlRe = /url\(\s*["']?([^"')]+)["']?\s*\)/gi;
    for (const m of css.matchAll(urlRe)) {
      const val = m[1].trim();
      if (!val || val.startsWith('data:') || val.startsWith('#')) continue;
      if (val.startsWith('http://') || val.startsWith('https://') || val.startsWith('//')) {
        // Already reported by checkExternalUrls; skip prefix duplication.
        continue;
      }
      if (!val.startsWith(PREFIX)) {
        errors.push(`[asset-prefix] dist/${relCss} url(${val}) is not under ${PREFIX}`);
        continue;
      }
      const target = resolveDistAsset(dist, val);
      if (!target || !existsSync(target)) {
        errors.push(`[missing-asset] dist/${relCss} url(${val}) does not exist in dist/`);
      }
    }
  }
}

function checkLocalFonts(dist, cssFiles, errors) {
  const assetsDir = join(dist, 'assets');
  if (!existsSync(assetsDir)) {
    errors.push('[missing-fonts] dist/assets directory is missing');
    return;
  }
  const woffs = readdirSync(assetsDir).filter((f) => f.toLowerCase().endsWith('.woff2'));
  if (!woffs.length) {
    errors.push('[missing-fonts] No .woff2 local font files found in dist/assets/');
    return;
  }
  for (const fam of REQUIRED_FONT_FAMILIES) {
    if (!woffs.some((f) => f.toLowerCase().includes(fam))) {
      errors.push(`[missing-fonts] Missing bundled .woff2 font for family "${fam}" in dist/assets/`);
    }
  }
  const cssText = cssFiles.map((f) => stripCssComments(readFileSync(f, 'utf8'))).join('\n');
  if (!/\.woff2\b/i.test(cssText)) {
    errors.push('[missing-fonts] Built CSS does not reference any bundled .woff2 font files');
  }
}

function extractStaticImports(jsCode) {
  const specs = [];
  const cleaned = stripJsComments(jsCode);
  // Static import/export-from forms and side-effect import '...'.
  // Dynamic import('...') is intentionally excluded.
  const re = /(?:^|[;{}()\s])(?:import|export)\s+(?:type\s+)?(?:[\s\S]*?\s+from\s+)?["']([^"']+)["']/gm;
  for (const m of cleaned.matchAll(re)) {
    const stmt = m[0];
    if (/\bimport\s*\(/.test(stmt)) continue;
    // Exclude bare `import "x"` only when preceded by something inside a word; regex guarantees boundary.
    const spec = m[1];
    // For `export { a } from './b'`, match gives './b'. For `import './a'`, match gives './a'.
    // Make sure statements like `export default "foo"` don't masquerade as imports:
    if (/export\s+(?!\{|\*|type\s)/.test(stmt.trimStart())) continue;
    specs.push(spec);
  }
  return specs;
}

function checkThreeChunkAndReachability(dist, htmlPath, errors) {
  const assetsDir = join(dist, 'assets');
  const assetFiles = existsSync(assetsDir) ? readdirSync(assetsDir) : [];
  const threeChunks = assetFiles.filter((f) => /^three-3d(?:[-.].+)?\.js$/i.test(f));
  if (threeChunks.length === 0) {
    errors.push('[three-chunk] No separate three-3d JS chunk found in dist/assets/');
    return;
  }
  const threeSet = new Set(threeChunks.map((f) => resolve(assetsDir, f)));

  const html = stripCommentsForExt(readFileSync(htmlPath, 'utf8'), '.html');
  const entryQueue = [];
  const entryRe = /<(script|link)\b[^>]*>/gi;
  for (const m of html.matchAll(entryRe)) {
    const tag = m[0];
    const isModuleScript = /<script\b/i.test(tag) && /\btype\s*=\s*["']module["']/i.test(tag);
    const isModulePreload = /<link\b/i.test(tag) && /\brel\s*=\s*["']modulepreload["']/i.test(tag);
    if (!isModuleScript && !isModulePreload) continue;
    const refMatch = tag.match(/\b(?:src|href)\s*=\s*["']([^"']+)["']/i);
    if (!refMatch) continue;
    const target = resolveDistAsset(dist, refMatch[1]);
    if (target && existsSync(target)) entryQueue.push({ file: target, chain: [relative(dist, target).replaceAll('\\', '/')] });
  }

  const visited = new Set();
  const stack = [...entryQueue];
  while (stack.length > 0) {
    const { file, chain } = stack.pop();
    if (visited.has(file)) continue;
    visited.add(file);
    if (threeSet.has(file)) {
      errors.push(`[three-reachable] three-3d chunk is statically reachable from index.html via: ${chain.join(' -> ')}`);
      continue;
    }
    if (!/\.(?:js|mjs)$/i.test(file)) continue;
    const code = readFileSync(file, 'utf8');
    const dir = posix.dirname('/' + relative(dist, file).replaceAll('\\', '/'));
    for (const spec of extractStaticImports(code)) {
      let target = null;
      if (spec.startsWith(PREFIX)) {
        target = resolveDistAsset(dist, spec);
      } else if (spec.startsWith('./') || spec.startsWith('../')) {
        const joined = posix.normalize(posix.join(dir, spec)).replace(/^\//, '');
        target = resolve(dist, joined);
      } else if (spec.startsWith('/')) {
        // Already checked by prefix logic if it's an asset, skip external paths here.
        continue;
      }
      if (!target || !existsSync(target)) continue;
      if (threeSet.has(target)) {
        const nextName = relative(dist, target).replaceAll('\\', '/');
        errors.push(`[three-reachable] three-3d chunk is statically reachable from index.html via: ${[...chain, nextName].join(' -> ')}`);
      } else if (!visited.has(target)) {
        const nextName = relative(dist, target).replaceAll('\\', '/');
        stack.push({ file: target, chain: [...chain, nextName] });
      }
    }
  }
}

const SAFE_CSP_KEYWORDS = new Set([
  "'self'",
  "'none'",
  "'unsafe-inline'",
  "'unsafe-eval'",
  "'wasm-unsafe-eval'",
  "'strict-dynamic'",
  "'report-sample'",
  'data:',
  'blob:',
  'asset:',
  'tauri:',
  'filesystem:',
  'mediastream:',
]);

const SAFE_CSP_HOST_RE = /^(?:(?:https?|wss?):\/\/)?(?:127\.0\.0\.1|localhost|tauri\.localhost|asset\.localhost)(?::(?:\d+|\*))?(?:\/.*)?$/i;

function checkTauriCsp(tauriConfPath, errors) {
  if (!existsSync(tauriConfPath)) return;
  let parsed;
  try {
    parsed = JSON.parse(readFileSync(tauriConfPath, 'utf8'));
  } catch (err) {
    errors.push(`[tauri-csp] Could not parse ${tauriConfPath}: ${err.message}`);
    return;
  }
  const csp = parsed?.app?.security?.csp;
  if (csp === undefined || csp === null) {
    errors.push(`[tauri-csp] ${tauriConfPath} is missing app.security.csp`);
    return;
  }
  let directives = [];
  if (typeof csp === 'string') {
    directives = csp.split(';').map((d) => d.trim()).filter(Boolean).map((d) => {
      const parts = d.split(/\s+/);
      return [parts[0], parts.slice(1)];
    });
  } else if (typeof csp === 'object') {
    directives = Object.entries(csp).map(([k, v]) => [k, Array.isArray(v) ? v : String(v).split(/\s+/).filter(Boolean)]);
  }
  for (const [name, sources] of directives) {
    if (name === 'upgrade-insecure-requests' || name === 'block-all-mixed-content') continue;
    for (const src of sources) {
      const token = src.trim();
      if (!token) continue;
      if (SAFE_CSP_KEYWORDS.has(token.toLowerCase())) continue;
      // Tauri's in-process command channel. It never leaves the window.
      if (name === 'connect-src' && (token === 'ipc:' || token === 'http://ipc.localhost')) continue;
      if (/^'nonce-[^']+'$|^'sha(?:256|384|512)-[^']+'$/i.test(token)) continue;
      if (token === '*' || /^https?:$|^wss?:$/i.test(token)) {
        errors.push(`[tauri-csp] Directive "${name}" allows wildcard/unrestricted scheme "${token}"`);
        continue;
      }
      if (!SAFE_CSP_HOST_RE.test(token)) {
        errors.push(`[tauri-csp] Directive "${name}" allows non-loopback host "${token}"`);
      }
    }
  }
}

function main() {
  const { root, tauriConf } = parseArgs(process.argv.slice(2));
  const dist = join(root, 'dist');
  const htmlPath = join(dist, 'index.html');
  const bundle = [...walk(dist)];

  if (!existsSync(htmlPath) || !['.js', '.css'].every((ext) => bundle.some((f) => extname(f).toLowerCase() === ext))) {
    console.error(`The production bundle at ${dist} is incomplete. Run npm run build first.`);
    process.exit(1);
  }

  const errors = [];
  const sourceFiles = [
    ...walk(join(root, 'src')),
    ...walk(join(root, 'public')),
    ...(existsSync(join(root, 'index.html')) ? [join(root, 'index.html')] : []),
  ];
  const allFiles = [...sourceFiles, ...bundle];
  const cssFiles = bundle.filter((f) => extname(f).toLowerCase() === '.css');

  checkExternalUrls(root, allFiles, errors);
  checkIndexAndCssAssets(dist, htmlPath, cssFiles, errors);
  checkLocalFonts(dist, cssFiles, errors);
  checkThreeChunkAndReachability(dist, htmlPath, errors);
  checkTauriCsp(tauriConf, errors);

  console.log(`verify:offline scanned ${allFiles.length} file(s), including ${bundle.length} in dist/.`);
  if (existsSync(tauriConf)) console.log(`verify:offline checked Tauri CSP: ${tauriConf}`);
  if (errors.length > 0) {
    console.error(`${errors.length} offline/isolation violation(s) found:`);
    for (const e of [...new Set(errors)]) console.error(`  ${e}`);
    process.exit(1);
  }
  console.log('verify:offline passed: offline-only, /v3/ assets, local fonts, isolated three-3d chunk.');
}

main();
