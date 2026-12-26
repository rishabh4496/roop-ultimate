// Shared helpers for .render-check browser checks: free ports, mock + vite preview lifecycle,
// guaranteed teardown (including Windows process trees), and Chromium launch.
import { spawn, spawnSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { createServer } from 'node:net';
import { dirname, join, resolve } from 'node:path';
import process from 'node:process';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const here = dirname(fileURLToPath(import.meta.url));
export const UI_ROOT = resolve(here, '..');
export const REPO_ROOT = resolve(UI_ROOT, '..');

export function findFreePort() {
  return new Promise((res, rej) => {
    const srv = createServer();
    srv.unref();
    srv.on('error', rej);
    srv.listen(0, '127.0.0.1', () => {
      const addr = srv.address();
      const port = typeof addr === 'object' && addr ? addr.port : 0;
      srv.close((err) => (err ? rej(err) : res(port)));
    });
  });
}

function killTree(child) {
  if (!child || child.exitCode !== null || !child.pid) return;
  try {
    if (process.platform === 'win32') {
      spawnSync('taskkill', ['/pid', String(child.pid), '/T', '/F'], { stdio: 'ignore' });
    } else {
      child.kill('SIGTERM');
    }
  } catch {
    // Process may have exited already.
  }
}

async function waitForUrl(url, timeoutMs = 45_000, label = url) {
  const deadline = Date.now() + timeoutMs;
  let lastErr = '';
  while (Date.now() < deadline) {
    try {
      const res = await fetch(url);
      if (res.ok) return;
      lastErr = `HTTP ${res.status}`;
    } catch (err) {
      lastErr = err instanceof Error ? err.message : String(err);
    }
    await new Promise((r) => setTimeout(r, 200));
  }
  throw new Error(`Timed out waiting for ${label} (${lastErr})`);
}

/**
 * Start the 1.0 mock API server and `vite preview` serving react-ui-v3/dist on free ports.
 * Returns { previewUrl, mockUrl, previewPort, mockPort, stop }.
 */
export async function startMockAndPreview({ uiRoot = UI_ROOT, repoRoot = REPO_ROOT, basePath = '/v3/' } = {}) {
  const tsxCli = join(repoRoot, 'node_modules', 'tsx', 'dist', 'cli.mjs');
  const viteBin = join(uiRoot, 'node_modules', 'vite', 'bin', 'vite.js');
  const distIndex = join(uiRoot, 'dist', 'index.html');
  if (!existsSync(distIndex)) {
    throw new Error(`${distIndex} is missing. Run \`npm run build\` in react-ui-v3 first.`);
  }
  if (!existsSync(tsxCli)) {
    throw new Error(`${tsxCli} is missing. Run \`npm ci --no-audit --no-fund\` at the repository root first.`);
  }

  const mockPort = await findFreePort();
  const previewPort = await findFreePort();
  const children = [];

  const stop = () => {
    for (const c of children.splice(0).reverse()) killTree(c);
  };
  const onSignal = () => {
    stop();
    process.exit(130);
  };
  process.once('SIGINT', onSignal);
  process.once('SIGTERM', onSignal);
  process.once('exit', stop);

  try {
    const mock = spawn(process.execPath, [tsxCli, 'react-ui/mock-server/server.ts'], {
      cwd: repoRoot,
      env: { ...process.env, NODE_ENV: 'production', PORT: String(mockPort) },
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    children.push(mock);
    await waitForUrl(`http://127.0.0.1:${mockPort}/api/meta`, 45_000, 'mock server');

    const preview = spawn(
      process.execPath,
      [viteBin, 'preview', '--host', '127.0.0.1', '--port', String(previewPort), '--strictPort'],
      {
        cwd: uiRoot,
        env: { ...process.env, ROOP_API_PORT: String(mockPort) },
        stdio: ['ignore', 'pipe', 'pipe'],
      },
    );
    children.push(preview);
    const previewUrl = `http://127.0.0.1:${previewPort}${basePath}`;
    await waitForUrl(previewUrl, 45_000, 'vite preview');

    return {
      previewUrl,
      mockUrl: `http://127.0.0.1:${mockPort}`,
      previewPort,
      mockPort,
      stop: () => {
        process.off('SIGINT', onSignal);
        process.off('SIGTERM', onSignal);
        process.off('exit', stop);
        stop();
      },
    };
  } catch (err) {
    stop();
    throw err;
  }
}

export async function launchChromium() {
  const executablePath = process.env.ROOP_CHROMIUM_EXECUTABLE || undefined;
  const channel = !executablePath ? (process.env.ROOP_E2E_BROWSER || undefined) : undefined;
  return chromium.launch({ headless: true, executablePath, channel });
}

export function attachPageErrorCollector(page) {
  const errors = [];
  page.on('pageerror', (err) => errors.push(`pageerror: ${err.message}`));
  page.on('console', (msg) => {
    if (msg.type() !== 'error') return;
    const text = msg.text();
    if (/favicon|ERR_CONNECTION_REFUSED|WebSocket|ws:\/\//i.test(text)) return;
    errors.push(`console.error: ${text}`);
  });
  return errors;
}

export function parseRootArg(argv, defaultRoot = UI_ROOT) {
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--root' && argv[i + 1]) return resolve(argv[++i]);
  }
  return defaultRoot;
}
