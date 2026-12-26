// Global E2E fixtures for React UI 3.0.
// - Fails every test on any console error, pageerror, or request to a non-loopback host.
// - Supplies engine-accurate shapes (from app/routes_*.py) for routes missing or mismatched
//   in react-ui/mock-server.
import { test as base, expect } from '@playwright/test';
import { meshPreviewStub } from '../scripts/mesh-stub.mjs';

export { expect };

export const PNG_1X1 = Buffer.from(
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==',
  'base64',
);
const PNG_DATA_URL = `data:image/png;base64,${PNG_1X1.toString('base64')}`;

// Engine-accurate payloads (app/routes_faceset.py, app/routes_models.py, app/routes_recognition.py,
// app/routes_output.py, app/routes_engine3d_preview.py).
export const ENGINE_SHAPES = {
  library: {
    dir: 'C:/mock/facesets',
    entries: [
      { filename: 'ava.fsz', name: 'ava', path: 'C:/mock/facesets/ava.fsz', size: 48_213, mtime: 1_764_300_000, faces: 4, thumb: PNG_DATA_URL },
      { filename: 'rhythm.fsz', name: 'rhythm', path: 'C:/mock/facesets/rhythm.fsz', size: 91_550, mtime: 1_764_310_000, faces: 1, thumb: PNG_DATA_URL },
    ],
  },
  integrity: {
    phase: 'idle',
    message: 'All model files verified.',
    busy: false,
    files: [
      { file: 'inswapper_128.onnx', family: 'inswapper', required: true, status: 'ok', bytes_done: 554_253_681, bytes_total: 554_253_681 },
      { file: 'hyperswap_1a_256.onnx', family: 'hyperswap', required: false, status: 'ok', bytes_done: 403_000_000, bytes_total: 403_000_000 },
      { file: 'GFPGANv1.4.onnx', family: 'gfpgan', required: false, status: 'missing', bytes_done: 0, bytes_total: 340_000_000 },
    ],
    download_bytes_done: 0,
    download_bytes_total: 0,
    download_percent: null,
    started_at: null,
    finished_at: null,
  },
  recognitionModels: {
    models: [
      { key: 'default', display_name: 'InsightFace w600k (ArcFace)', dim: 512, description: 'Default face recognition backbone', downloaded: true, status: 'ready' },
      { key: 'adaface', display_name: 'AdaFace IR-101', dim: 512, description: 'Quality-adaptive margin loss backbone', downloaded: true, status: 'ready' },
      { key: 'facenet512', display_name: 'FaceNet-512', dim: 512, description: 'VGGFace2 trained Inception-ResNet', downloaded: false, status: 'missing', status_reason: 'not downloaded' },
    ],
  },
  provenanceReceipt: {
    status: 'ok',
    schema: 'roop.provenance.v2',
    algorithm: 'Ed25519',
    legacy_schema: 'roop.provenance.v1',
    disclosure: 'Synthetic media generated locally with Roop Ultimate.',
    enabled: true,
    watermark_enabled: false,
  },
};

export interface V3Fixture {
  errors: string[];
  outsideRequests: string[];
  posts: Array<{ path: string; body: unknown }>;
  posted: (path: string) => boolean;
  bodiesOf: (path: string) => unknown[];
}

function isLoopbackHost(url: URL): boolean {
  return url.hostname === '127.0.0.1' || url.hostname === 'localhost' || url.hostname === '[::1]';
}

export const test = base.extend<{ v3: V3Fixture }>({
  v3: [
    async ({ page, context }, use) => {
      // Optional slow-run reproduction controls; unset in the normal suite.
      const throttleRate = Number(process.env.E2E_CPU_THROTTLE_RATE);
      if (throttleRate > 1) {
        const cdp = await context.newCDPSession(page);
        await cdp.send('Emulation.setCPUThrottlingRate', { rate: throttleRate });
      }
      const errors: string[] = [];
      const outsideRequests: string[] = [];
      const posts: Array<{ path: string; body: unknown }> = [];

      // Block and record any non-loopback HTTP/WS request.
      await context.route(
        (u) => /^(?:https?|wss?):$/i.test(u.protocol) && !isLoopbackHost(u),
        (route) => {
          outsideRequests.push(route.request().url());
          return route.abort();
        },
      );

      page.on('console', (msg) => {
        if (msg.type() === 'error') errors.push(`console.error: ${msg.text()}`);
      });
      page.on('pageerror', (err) => {
        errors.push(`pageerror: ${err.message}`);
      });
      page.on('request', (req) => {
        const u = new URL(req.url());
        if (req.method() !== 'POST' || !u.pathname.startsWith('/api/')) return;
        let body: unknown = null;
        try {
          body = JSON.parse(req.postData() || 'null');
        } catch {
          body = null; // multipart upload
        }
        posts.push({ path: u.pathname, body });
      });

      // V3 / engine-shape routes missing or mismatched in react-ui/mock-server.
      await page.route((u) => u.pathname === '/api/v2/engine3d/mesh-preview', (route) =>
        route.fulfill({ json: meshPreviewStub() }),
      );
      await page.route((u) => u.pathname === '/api/v2/desktop/register-local-paths', (route) =>
        route.fulfill({ status: 401, json: { message: 'desktop token required' } }),
      );
      await page.route((u) => u.pathname === '/api/preview/authorize', async (route) => {
        const delay = Number(process.env.E2E_AUTHORIZE_DELAY_MS);
        if (delay > 0) await new Promise((resolve) => setTimeout(resolve, delay));
        return route.fulfill({ json: { preview_consent_id: 'e2e-v3-preview-consent' } });
      });
      await page.route((u) => u.pathname === '/api/preview/consent/revoke', (route) =>
        route.fulfill({ json: { ok: true } }),
      );
      await page.route((u) => u.pathname === '/api/faceset/library', (route) =>
        route.fulfill({ json: ENGINE_SHAPES.library }),
      );
      await page.route((u) => u.pathname === '/api/models/catalog', (route) =>
        route.fulfill({ json: { status: 'unavailable', models: {}, swappers: [], maskers: [], restorers: [] } }),
      );
      await page.route((u) => u.pathname === '/api/models/integrity', (route) =>
        route.fulfill({ json: ENGINE_SHAPES.integrity }),
      );
      await page.route((u) => u.pathname === '/api/recognition/models', (route) =>
        route.fulfill({ json: ENGINE_SHAPES.recognitionModels }),
      );
      await page.route((u) => u.pathname === '/api/provenance/receipt', (route) =>
        route.fulfill({ json: ENGINE_SHAPES.provenanceReceipt }),
      );
      await page.route((u) => u.pathname.startsWith('/outputs/'), (route) =>
        route.fulfill({ contentType: 'image/png', body: PNG_1X1 }),
      );

      // Reset shared mock state before each test.
      await page.request.post('/api/queue/stop', { data: {} });
      await page.request.post('/api/stop', { data: {} });
      await page.request.post('/api/queue/clear', { data: { keep_running: false } });

      const v3: V3Fixture = {
        errors,
        outsideRequests,
        posts,
        posted: (path) => posts.some((p) => p.path === path),
        bodiesOf: (path) => posts.filter((p) => p.path === path).map((p) => p.body),
      };

      await use(v3);

      expect(outsideRequests, 'no request may leave loopback').toEqual([]);
      expect(errors, 'no console or page errors allowed').toEqual([]);
    },
    { auto: true },
  ],
});
