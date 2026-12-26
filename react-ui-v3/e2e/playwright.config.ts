// Playwright configuration for React UI 3.0 E2E tests.
// Serves the production build (`vite preview`, base /v3/) backed by the 1.0 mock API server
// on free ports (overridable via E2E_V3_PREVIEW_PORT and E2E_V3_MOCK_PORT).
import { defineConfig, devices } from '@playwright/test';
import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const uiRoot = join(here, '..');
const repoRoot = join(uiRoot, '..');

if (!existsSync(join(repoRoot, 'node_modules', 'tsx', 'dist', 'cli.mjs'))) {
  throw new Error(
    'Root mock server tooling is missing. Run `npm ci --no-audit --no-fund` at the repository root first.',
  );
}

function allocateFreePort(): number {
  const out = execFileSync(
    process.execPath,
    [
      '-e',
      "import('node:net').then(({createServer})=>{const s=createServer();s.listen(0,'127.0.0.1',()=>{const a=s.address();console.log(typeof a==='object'&&a?a.port:0);s.close();});})",
    ],
    { encoding: 'utf8' },
  ).trim();
  const port = Number.parseInt(out, 10);
  if (!Number.isInteger(port) || port <= 0 || port > 65535) {
    throw new Error(`Could not allocate free port (got "${out}")`);
  }
  return port;
}

const previewPort = Number(process.env.E2E_V3_PREVIEW_PORT) || allocateFreePort();
const mockPort = Number(process.env.E2E_V3_MOCK_PORT) || allocateFreePort();
process.env.E2E_V3_PREVIEW_PORT = String(previewPort);
process.env.E2E_V3_MOCK_PORT = String(mockPort);

export const PREVIEW_PORT = previewPort;
export const MOCK_PORT = mockPort;

const node = `"${process.execPath}"`;

export default defineConfig({
  testDir: here,
  testMatch: '*.spec.ts',
  globalSetup: join(here, 'global-setup.ts'),
  outputDir: join(here, 'test-results'),
  reporter: [['list'], ['html', { open: 'never', outputFolder: join(here, 'playwright-report') }]],
  // One worker: the mock server holds single-process mutable state (cast, queue, active render).
  workers: 1,
  fullyParallel: false,
  retries: 0,
  timeout: 60_000,
  expect: { timeout: 10_000 },
  use: {
    baseURL: `http://127.0.0.1:${PREVIEW_PORT}/v3/`,
    ...devices['Desktop Chrome'],
    channel: process.env.ROOP_E2E_BROWSER || undefined,
    launchOptions: process.env.ROOP_CHROMIUM_EXECUTABLE
      ? { executablePath: process.env.ROOP_CHROMIUM_EXECUTABLE }
      : undefined,
    viewport: { width: 1440, height: 900 },
    trace: 'retain-on-failure',
  },
  webServer: [
    {
      command: `${node} ${join(repoRoot, 'node_modules', 'tsx', 'dist', 'cli.mjs')} react-ui/mock-server/server.ts`,
      cwd: repoRoot,
      env: { NODE_ENV: 'production', PORT: String(MOCK_PORT) },
      url: `http://127.0.0.1:${MOCK_PORT}/api/meta`,
      reuseExistingServer: false,
      timeout: 60_000,
    },
    {
      command: `${node} ${join(uiRoot, 'node_modules', 'vite', 'bin', 'vite.js')} preview --host 127.0.0.1 --port ${PREVIEW_PORT} --strictPort`,
      cwd: uiRoot,
      env: { ROOP_API_PORT: String(MOCK_PORT) },
      url: `http://127.0.0.1:${PREVIEW_PORT}/v3/`,
      reuseExistingServer: false,
      timeout: 60_000,
    },
  ],
});
