// Gate: Contract D (desktop bridge). Verifies both:
//   1. Browser fallback (no Tauri runtime present): isDesktop === false, runtime === 'browser',
//      pickFiles resolves [], revealInExplorer resolves false, getBackendStatus returns { running, url }.
//   2. Mocked Tauri 2 runtime injected before load: isDesktop === true, runtime === 'tauri-v2',
//      pickFiles / revealInExplorer / notify / getBackendStatus invoke Tauri IPC cleanly.
//
// Usage: node .render-check/render-desktop-bridge.mjs [--url <http://...>]
import process from 'node:process';
import { attachPageErrorCollector, launchChromium, startMockAndPreview } from './helpers.mjs';

function parseUrlArg(argv) {
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--url' && argv[i + 1]) return argv[++i];
  }
  return null;
}

const explicitUrl = parseUrlArg(process.argv.slice(2));
const servers = explicitUrl ? null : await startMockAndPreview();
const baseUrl = explicitUrl || servers.previewUrl;
let browser;

async function checkBrowserFallback(browserObj, url) {
  const ctx = await browserObj.newContext({ viewport: { width: 1280, height: 720 } });
  const page = await ctx.newPage();
  const errors = attachPageErrorCollector(page);
  await page.goto(url, { waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(300);

  const result = await page.evaluate(async () => {
    const b = window.__ROOP_DESKTOP_BRIDGE__;
    if (!b) return { missing: true };
    const picked = await b.pickFiles({ multiple: true, kinds: ['video'] });
    const revealed = await b.revealInExplorer('C:/nonexistent/file.mp4');
    const status = await b.getBackendStatus();
    const unsub = b.onNativeFileDrop(() => {});
    const unsubIsFn = typeof unsub === 'function';
    if (unsubIsFn) unsub();
    return {
      missing: false,
      isDesktop: b.isDesktop,
      runtime: b.runtime,
      backendUrl: b.backendUrl,
      picked,
      revealed,
      status,
      unsubIsFn,
    };
  });
  await ctx.close();

  const failures = [];
  if (result.missing) failures.push('browser: window.__ROOP_DESKTOP_BRIDGE__ is not exposed');
  else {
    if (result.isDesktop !== false) failures.push(`browser: expected isDesktop=false, got ${result.isDesktop}`);
    if (result.runtime !== 'browser') failures.push(`browser: expected runtime='browser', got ${result.runtime}`);
    if (!Array.isArray(result.picked) || result.picked.length !== 0) failures.push(`browser: expected pickFiles()=[], got ${JSON.stringify(result.picked)}`);
    if (result.revealed !== false) failures.push(`browser: expected revealInExplorer()=false, got ${result.revealed}`);
    if (!result.status || typeof result.status.running !== 'boolean' || typeof result.status.url !== 'string') {
      failures.push(`browser: getBackendStatus() returned bad shape: ${JSON.stringify(result.status)}`);
    }
    if (!result.unsubIsFn) failures.push('browser: onNativeFileDrop() must return an unsubscribe function');
  }
  if (errors.length > 0) failures.push(`browser page errors:\n  ${errors.join('\n  ')}`);
  return failures;
}

async function checkMockedTauriRuntime(browserObj, url) {
  const ctx = await browserObj.newContext({ viewport: { width: 1280, height: 720 } });
  const page = await ctx.newPage();
  const errors = attachPageErrorCollector(page);

  await page.addInitScript(() => {
    const calls = [];
    window.__MOCK_TAURI_CALLS__ = calls;
    const listeners = new Map();
    const invoke = async (cmd, args) => {
      calls.push({ cmd, args: args ?? null });
      // The names of desktop-tauri/src-tauri/src/lib.rs, exactly: a renamed command must fail here.
      if (cmd === 'pick_media_files') return ['C:/media/clip.mp4'];
      if (cmd === 'reveal_in_explorer') return true;
      if (cmd === 'get_backend_info') return { running: true, url: 'http://127.0.0.1:8001', pid: 4242 };
      if (/listen/i.test(cmd)) {
        const id = calls.length;
        listeners.set(id, args?.event);
        return id;
      }
      if (/unlisten/i.test(cmd)) return undefined;
      return null;
    };
    window.__TAURI_INTERNALS__ = {
      invoke,
      transformCallback: (cb) => {
        const id = Math.floor(Math.random() * 1e9);
        window[`_${id}`] = cb;
        return id;
      },
      metadata: { currentWindow: { label: 'main' }, currentWebview: { label: 'main' } },
    };
    window.__TAURI__ = { core: { invoke } };
  });

  await page.goto(url, { waitUntil: 'domcontentloaded' });
  await page.waitForTimeout(300);

  const result = await page.evaluate(async () => {
    const b = window.__ROOP_DESKTOP_BRIDGE__;
    if (!b) return { missing: true };
    const picked = await b.pickFiles({ multiple: false, kinds: ['video'] });
    const revealed = await b.revealInExplorer('C:/media/clip.mp4');
    await b.notify('Roop', 'Ready');
    const status = await b.getBackendStatus();
    const unsub = b.onNativeFileDrop(() => {});
    const unsubIsFn = typeof unsub === 'function';
    if (unsubIsFn) unsub();
    return {
      missing: false,
      isDesktop: b.isDesktop,
      runtime: b.runtime,
      backendUrl: b.backendUrl,
      picked,
      revealed,
      status,
      unsubIsFn,
      calls: window.__MOCK_TAURI_CALLS__,
    };
  });
  await ctx.close();

  const failures = [];
  if (result.missing) failures.push('tauri: window.__ROOP_DESKTOP_BRIDGE__ is not exposed');
  else {
    if (result.isDesktop !== true) failures.push(`tauri: expected isDesktop=true, got ${result.isDesktop}`);
    if (result.runtime !== 'tauri-v2') failures.push(`tauri: expected runtime='tauri-v2', got ${result.runtime}`);
    if (!Array.isArray(result.picked) || result.picked.length === 0) failures.push(`tauri: expected pickFiles() to return mocked paths, got ${JSON.stringify(result.picked)}`);
    if (result.revealed !== true) failures.push(`tauri: expected revealInExplorer()=true, got ${result.revealed}`);
    if (!result.status || result.status.running !== true) failures.push(`tauri: expected getBackendStatus().running=true, got ${JSON.stringify(result.status)}`);
    if (!result.unsubIsFn) failures.push('tauri: onNativeFileDrop() must return an unsubscribe function');
    if (!Array.isArray(result.calls) || result.calls.length === 0) failures.push('tauri: bridge made zero __TAURI_INTERNALS__.invoke calls');
  }
  if (errors.length > 0) failures.push(`tauri page errors:\n  ${errors.join('\n  ')}`);
  return failures;
}

try {
  browser = await launchChromium();
  const failures = [
    ...(await checkBrowserFallback(browser, baseUrl)),
    ...(await checkMockedTauriRuntime(browser, baseUrl)),
  ];
  if (failures.length > 0) {
    console.error('FAIL render-desktop-bridge:');
    for (const f of failures) console.error(`  ${f}`);
    process.exitCode = 1;
  } else {
    console.log('PASS render-desktop-bridge: browser fallback and mocked Tauri v2 runtime verified.');
  }
} finally {
  if (browser) await browser.close();
  if (servers) servers.stop();
}
