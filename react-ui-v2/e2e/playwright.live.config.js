// React UI 2.0 against the REAL engine: `npm run test:e2e:live` in react-ui-v2.
//
// Not part of `npm run test:e2e`. Use an idle backend serving /v2/ with no runnable queue jobs,
// output clearing off, a time-stamped output template, and a disposable video, person and source.
// It renders twice on the GPU, keeps any output, adds and removes a queue job, and restores In/Out.
//
//   ROOP_V2_LIVE_URL   the backend (default http://127.0.0.1:42003)
import { defineConfig, devices } from '@playwright/test';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const BASE = (process.env.ROOP_V2_LIVE_URL || 'http://127.0.0.1:42003').replace(/\/$/, '');

export default defineConfig({
  testDir: here,
  testMatch: ['live.spec.js', 'live-smoke.spec.js'],
  outputDir: join(here, 'test-results-live'),
  reporter: [['list']],
  workers: 1,
  retries: 0,
  // A cold engine builds its TensorRT engines on the first render.
  timeout: 30 * 60_000,
  expect: { timeout: 20_000 },
  use: {
    baseURL: `${BASE}/v2/`,
    ...devices['Desktop Chrome'],
    channel: process.env.ROOP_E2E_BROWSER || undefined,
    viewport: { width: 1600, height: 960 },
    reducedMotion: 'reduce',
    trace: 'retain-on-failure',
  },
});
