import { expect, test } from '@playwright/test';
import { SCREENS } from './fixtures';

test('the production bundle opens every screen against the real backend', async ({ page, baseURL }) => {
  test.setTimeout(90_000);
  const errors = [];
  const telemetry = [];
  const origin = new URL(baseURL).origin;
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(msg.text());
  });
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('request', (request) => {
    const url = new URL(request.url());
    if (/^https?:$/.test(url.protocol) && url.origin !== origin) errors.push(`External request: ${url}`);
  });
  page.on('requestfailed', (request) => {
    if (new URL(request.url()).pathname.startsWith('/api/')) {
      errors.push(`${request.method()} ${request.url()}: ${request.failure()?.errorText}`);
    }
  });
  page.on('response', (response) => {
    if (response.status() >= 400) errors.push(`HTTP ${response.status()} ${response.url()}`);
  });
  page.on('websocket', (socket) => {
    if (new URL(socket.url()).pathname !== '/ws/telemetry') return;
    socket.on('framereceived', ({ payload }) => telemetry.push(payload));
    socket.on('socketerror', (error) => errors.push(error));
  });

  await page.addInitScript(() => sessionStorage.setItem('roop_v2_booted', '1'));
  for (const { route, root } of SCREENS) {
    await test.step(route, async () => {
      await page.goto(`./?smoke=${route}#/${route}`, { waitUntil: 'networkidle' });
      await expect(page.getByTestId(root)).toBeVisible();
    });
  }
  await expect.poll(() => telemetry.length).toBeGreaterThan(0);
  expect(() => JSON.parse(telemetry[0].toString())).not.toThrow();
  expect(errors).toEqual([]);
});
