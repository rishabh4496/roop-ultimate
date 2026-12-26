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
    const notifications = [];
    const listeners = new Map();
    const unlistened = [];
    window.__MOCK_TAURI_CALLS__ = calls;
    window.__MOCK_TAURI_NOTIFICATIONS__ = notifications;
    window.__MOCK_TAURI_LISTENERS__ = listeners;
    window.__MOCK_TAURI_UNLISTENED__ = unlistened;
    const invoke = async (cmd, args) => {
      calls.push({ cmd, args: args ?? null });
      // The names of desktop-tauri/src-tauri/src/lib.rs, exactly: a renamed command must fail here.
      if (cmd === 'pick_media_files') return ['C:/media/clip.mp4'];
      if (cmd === 'reveal_in_explorer') return true;
      if (cmd === 'get_backend_info') return { running: true, url: 'http://127.0.0.1:8001', pid: 4242 };
      throw new Error(`unexpected mocked Tauri command: ${cmd}`);
    };
    const listen = async (event, handler) => {
      calls.push({ cmd: 'event.listen', args: { event } });
      listeners.set(event, handler);
      return () => {
        unlistened.push(event);
        listeners.delete(event);
      };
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
    window.__TAURI__ = {
      core: { invoke },
      event: { listen },
      notification: {
        isPermissionGranted: async () => true,
        sendNotification: async (opts) => { notifications.push(opts); },
      },
    };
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
    const dropped = [];
    const unsub = b.onNativeFileDrop((paths) => dropped.push(paths));
    await Promise.resolve();
    await Promise.resolve();
    const handler = window.__MOCK_TAURI_LISTENERS__.get('roop://native-file-drop');
    if (handler) handler({ payload: { paths: ['C:/media/drop.mp4', ''] } });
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
      dropped,
      unsubIsFn,
      calls: window.__MOCK_TAURI_CALLS__,
      notifications: window.__MOCK_TAURI_NOTIFICATIONS__,
      unlistened: window.__MOCK_TAURI_UNLISTENED__,
    };
  });
  await ctx.close();

  const failures = [];
  if (result.missing) failures.push('tauri: window.__ROOP_DESKTOP_BRIDGE__ is not exposed');
  else {
    if (result.isDesktop !== true) failures.push(`tauri: expected isDesktop=true, got ${result.isDesktop}`);
    if (result.runtime !== 'tauri-v2') failures.push(`tauri: expected runtime='tauri-v2', got ${result.runtime}`);
    if (!Array.isArray(result.picked) || result.picked.length !== 1 || result.picked[0] !== 'C:/media/clip.mp4') {
      failures.push(`tauri: expected pickFiles() to return ['C:/media/clip.mp4'], got ${JSON.stringify(result.picked)}`);
    }
    if (result.revealed !== true) failures.push(`tauri: expected revealInExplorer()=true, got ${result.revealed}`);
    if (!result.status || result.status.running !== true || result.status.pid !== 4242) {
      failures.push(`tauri: expected getBackendStatus()={running:true,pid:4242}, got ${JSON.stringify(result.status)}`);
    }
    if (!result.unsubIsFn) failures.push('tauri: onNativeFileDrop() must return an unsubscribe function');
    if (JSON.stringify(result.dropped) !== JSON.stringify([['C:/media/drop.mp4']])) {
      failures.push(`tauri: expected onNativeFileDrop to filter and deliver ['C:/media/drop.mp4'], got ${JSON.stringify(result.dropped)}`);
    }
    if (!Array.isArray(result.unlistened) || !result.unlistened.includes('roop://native-file-drop')) {
      failures.push(`tauri: expected unsubscribe to detach roop://native-file-drop listener, got ${JSON.stringify(result.unlistened)}`);
    }
    if (!Array.isArray(result.notifications) || result.notifications.length !== 1 || result.notifications[0]?.title !== 'Roop') {
      failures.push(`tauri: expected notify() to call mocked Tauri notification API, got ${JSON.stringify(result.notifications)}`);
    }
    const calledCmds = new Set((result.calls || []).map((c) => c.cmd));
    for (const requiredCmd of ['pick_media_files', 'reveal_in_explorer', 'get_backend_info', 'event.listen']) {
      if (!calledCmds.has(requiredCmd)) {
        failures.push(`tauri: expected bridge to invoke '${requiredCmd}', saw ${JSON.stringify([...calledCmds])}`);
      }
    }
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
