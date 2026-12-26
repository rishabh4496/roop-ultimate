import assert from 'node:assert/strict';
import {
  NATIVE_DROP_EVENT,
  createDesktopBridge,
  registerLocalPaths,
  type DesktopWindowLike,
} from '../src/desktop/bridge';
import {
  classifyDropZone,
  routeBrowserDrop,
  routeDesktopDrop,
} from '../src/shell/DropOverlay';

export default async function runDesktopUnitChecks(): Promise<void> {
  // 1. Browser fallback bridge
  const browser = createDesktopBridge({ location: { origin: 'http://127.0.0.1:8001' } });
  assert.equal(browser.isDesktop, false);
  assert.equal(browser.runtime, 'browser');
  assert.equal(browser.backendUrl, 'http://127.0.0.1:8001');
  assert.deepEqual(await browser.pickFiles(), []);
  assert.equal(await browser.revealInExplorer('C:\\temp\\a.mp4'), false);
  const stopBrowser = browser.onNativeFileDrop(() => {
    throw new Error('browser fallback must not fire native drop');
  });
  stopBrowser();
  const status = await browser.getBackendStatus();
  assert.equal(status.running, true);
  assert.equal(status.url, 'http://127.0.0.1:8001');

  // Browser registerLocalPaths refuses cleanly without issuing a fetch
  let fetchCalled = false;
  const fallbackReg = await registerLocalPaths(['C:\\media\\clip.mp4'], 'target', {
    win: { location: { origin: 'http://127.0.0.1:8001' } },
    fetchImpl: async () => {
      fetchCalled = true;
      throw new Error('fetch must not be called without desktop runtime');
    },
  });
  assert.equal(fetchCalled, false);
  assert.equal(fallbackReg.accepted.length, 0);
  assert.equal(fallbackReg.rejected.length, 1);

  // 2. Mocked Tauri 2 runtime via window.__TAURI__ (withGlobalTauri: true)
  const invoked: Array<{ cmd: string; args?: Record<string, unknown> }> = [];
  const notified: Array<{ title: string; body?: string }> = [];
  let dropCallback: ((event: { payload: unknown }) => void) | null = null;
  let unlistened = false;

  const mockTauriWin: DesktopWindowLike = {
    location: { origin: 'http://127.0.0.1:9009' },
    __TAURI__: {
      core: {
        invoke: async <T,>(cmd: string, args?: Record<string, unknown>): Promise<T> => {
          invoked.push({ cmd, args });
          if (cmd === 'pick_media_files') {
            return ['C:\\media\\face.png', 'C:\\media\\clip.mp4'] as unknown as T;
          }
          if (cmd === 'reveal_in_explorer') {
            return true as unknown as T;
          }
          if (cmd === 'get_backend_info') {
            return {
              running: true,
              url: 'http://127.0.0.1:9009',
              port: 9009,
              pid: 4242,
              attached: false,
              desktopToken: 'tok-abc-123',
            } as unknown as T;
          }
          throw new Error(`unexpected command ${cmd}`);
        },
      },
      event: {
        listen: async (eventName, handler) => {
          assert.equal(eventName, NATIVE_DROP_EVENT);
          dropCallback = handler;
          return () => {
            unlistened = true;
          };
        },
      },
      notification: {
        isPermissionGranted: async () => true,
        sendNotification: async (opts) => {
          notified.push(opts);
        },
      },
    },
  };

  const tauri = createDesktopBridge(mockTauriWin);
  assert.equal(tauri.isDesktop, true);
  assert.equal(tauri.runtime, 'tauri-v2');
  assert.deepEqual(await tauri.pickFiles({ multiple: true, kinds: ['image', 'video'] }), [
    'C:\\media\\face.png',
    'C:\\media\\clip.mp4',
  ]);
  assert.equal(await tauri.revealInExplorer('C:\\media\\clip.mp4'), true);
  assert.equal(await tauri.revealInExplorer('   '), false);
  await tauri.notify('Render complete', 'Saved output.mp4');
  assert.deepEqual(notified, [{ title: 'Render complete', body: 'Saved output.mp4' }]);
  assert.deepEqual(await tauri.getBackendStatus(), {
    running: true,
    url: 'http://127.0.0.1:9009',
    pid: 4242,
  });

  const receivedDrops: string[][] = [];
  const stopDrop = tauri.onNativeFileDrop((paths) => receivedDrops.push(paths));
  await Promise.resolve();
  assert.ok(dropCallback !== null);
  (dropCallback as (event: { payload: unknown }) => void)({
    payload: { paths: ['C:\\media\\a.mp4', ''] },
  });
  assert.deepEqual(receivedDrops, [['C:\\media\\a.mp4']]);
  stopDrop();
  assert.equal(unlistened, true);

  // 3. Minimal window.__TAURI_INTERNALS__ detection + plugin:notification IPC fallback
  const pluginCalls: Array<{ cmd: string; args?: Record<string, unknown> }> = [];
  const internalsWin: DesktopWindowLike = {
    location: { origin: 'http://127.0.0.1:8123' },
    __TAURI_INTERNALS__: {
      invoke: async <T,>(cmd: string, args?: Record<string, unknown>): Promise<T> => {
        pluginCalls.push({ cmd, args });
        if (cmd === 'get_backend_info') {
          return { running: true, url: 'http://127.0.0.1:8123', attached: true, desktopToken: null } as unknown as T;
        }
        if (cmd === 'plugin:notification|is_permission_granted') return null as unknown as T;
        if (cmd === 'plugin:notification|request_permission') return 'granted' as unknown as T;
        if (cmd === 'plugin:notification|notify') return undefined as unknown as T;
        return [] as unknown as T;
      },
    },
  };
  const internalsBridge = createDesktopBridge(internalsWin);
  assert.equal(internalsBridge.isDesktop, true);
  assert.equal(internalsBridge.runtime, 'tauri-v2');
  await internalsBridge.notify('Done', 'Saved');
  assert.deepEqual(pluginCalls.map((c) => c.cmd), [
    'plugin:notification|is_permission_granted',
    'plugin:notification|request_permission',
    'plugin:notification|notify',
  ]);
  assert.deepEqual(pluginCalls[2].args, { options: { title: 'Done', body: 'Saved' } });

  // Attached backend (no token) refuses path registration cleanly
  const attachedReg = await registerLocalPaths(['C:\\media\\clip.mp4'], 'target', {
    win: internalsWin,
    fetchImpl: async () => {
      throw new Error('fetch must not be called when backend has no desktop token');
    },
  });
  assert.equal(attachedReg.accepted.length, 0);
  assert.match(attachedReg.rejected[0].reason, /without a token/i);

  // 4. registerLocalPaths posts X-Roop-Desktop-Token header
  let capturedUrl = '';
  let capturedHeader = '';
  let capturedBody = '';
  const okReg = await registerLocalPaths(['C:\\media\\face.png'], 'source', {
    win: mockTauriWin,
    fetchImpl: async (input, init) => {
      capturedUrl = String(input);
      const headers = new Headers(init?.headers);
      capturedHeader = headers.get('x-roop-desktop-token') ?? '';
      capturedBody = String(init?.body ?? '');
      return new Response(
        JSON.stringify({
          kind: 'source',
          accepted: ['c:\\media\\face.png'],
          rejected: [],
          roots_registered: ['c:\\media'],
        }),
        { status: 200, headers: { 'Content-Type': 'application/json' } },
      );
    },
  });
  assert.equal(capturedUrl, 'http://127.0.0.1:9009/api/v2/desktop/register-local-paths');
  assert.equal(capturedHeader, 'tok-abc-123');
  assert.deepEqual(JSON.parse(capturedBody), { paths: ['C:\\media\\face.png'], kind: 'source' });
  assert.deepEqual(okReg.accepted, ['c:\\media\\face.png']);

  // 5. Drop zone routing (browser files + desktop paths + rejections)
  assert.equal(classifyDropZone(100, 1000), 'source');
  assert.equal(classifyDropZone(800, 1000), 'target');

  const sourceFiles: File[] = [];
  const targetFiles: File[] = [];
  const sourcePaths: string[] = [];
  const targetPaths: string[] = [];
  const notices: string[] = [];
  const handlers = {
    onSourceFiles: (f: File[]) => {
      sourceFiles.push(...f);
    },
    onTargetFiles: (f: File[]) => {
      targetFiles.push(...f);
    },
    onSourcePaths: (p: string[]) => {
      sourcePaths.push(...p);
    },
    onTargetPaths: (p: string[]) => {
      targetPaths.push(...p);
    },
  };
  const reporter = (msg: string) => notices.push(msg);

  const bRes = await routeBrowserDrop(
    [
      new File(['a'], 'face.png', { type: 'image/png' }),
      new File(['b'], 'clip.mp4', { type: 'video/mp4' }),
      new File(['c'], 'notes.txt', { type: 'text/plain' }),
    ],
    'source',
    handlers,
    reporter,
  );
  assert.equal(bRes.accepted.length, 1);
  assert.equal(bRes.rejected.length, 2);
  assert.equal(sourceFiles.length, 1);
  assert.equal(sourceFiles[0].name, 'face.png');
  assert.equal(targetFiles.length, 0);
  assert.equal(notices.length, 2);

  notices.length = 0;
  const dRes = await routeDesktopDrop(
    ['C:\\media\\clip.mp4', 'C:\\media\\bad.txt'],
    'target',
    handlers,
    reporter,
    {
      win: mockTauriWin,
      fetchImpl: async () =>
        new Response(
          JSON.stringify({
            kind: 'target',
            accepted: ['c:\\media\\clip.mp4'],
            rejected: [{ path: 'C:\\media\\bad.txt', reason: 'unsupported extension' }],
            roots_registered: ['c:\\media'],
          }),
          { status: 200, headers: { 'Content-Type': 'application/json' } },
        ),
    },
  );
  assert.deepEqual(dRes.accepted, ['c:\\media\\clip.mp4']);
  assert.deepEqual(targetPaths, ['c:\\media\\clip.mp4']);
  assert.equal(sourcePaths.length, 0);
  assert.equal(notices.length, 1);
  assert.match(notices[0], /unsupported extension/);
}
