import { readFile } from 'node:fs/promises';
import { test, expect } from './fixtures.js';

const still = (color) => `<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360"><rect width="100%" height="100%" fill="${color}"/></svg>`;
const swapImage = `data:image/svg+xml,${encodeURIComponent(still('blue'))}`;

const openStudio = (page) => page.goto('#/studio', { waitUntil: 'domcontentloaded' });

test('Studio holds preview inference during a render and requests the current frame when it ends', async ({ page, v2 }) => {
  let state = { processing: true, paused: false, started_at: Date.now() / 1000 };
  let socket;
  await page.route('**/api/progress', (route) => route.fulfill({ json: state }));
  await page.routeWebSocket('**/ws/telemetry', (ws) => {
    socket = ws;
    ws.send(JSON.stringify({ event: 'hello', ...state }));
  });
  // Entering Studio after the shell already knows about the render removes startup ordering from the test.
  await page.goto('#/batch');
  await expect(page.getByTestId('run-controls-compact')).toBeVisible();
  await page.getByTestId('dock-studio').click();
  await expect(page.getByTestId('viewport-status')).toContainText('preview paused');
  await expect(page.getByAltText('Target frame')).toBeVisible();
  await page.waitForTimeout(350); // longer than the viewport's 220 ms inference debounce
  expect(v2.bodiesOf('/api/preview')).toHaveLength(0);
  const first = page.waitForRequest((req) => new URL(req.url()).pathname === '/api/preview');
  state = { ...state, processing: false };
  socket.send(JSON.stringify({ event: 'progress', ...state }));
  await first;
  await expect(page.getByAltText('Preview', { exact: true })).toBeVisible();
  expect(v2.bodiesOf('/api/preview')).toHaveLength(1);
});

test('Space activates a focused preview button without starting playback', async ({ page }) => {
  await page.setViewportSize({ width: 1920, height: 1080 });
  await openStudio(page);
  await page.getByTestId('pv-z100').click();
  await expect(page.getByTestId('pv-zoom-chip')).toHaveText('100%');
  const fit = page.getByTestId('pv-fit');
  await fit.focus();
  await page.keyboard.press('Space');
  await expect(page.getByTestId('pv-zoom-chip')).toContainText('Fit');
  await expect(page.getByRole('button', { name: 'Play', exact: true })).toBeVisible();
});

test('snapshot at the zero-percent wipe endpoint captures the visible swap', async ({ page }) => {
  await page.setViewportSize({ width: 1920, height: 1080 });
  await page.route('**/api/target/preview?**', (route) => route.fulfill({ contentType: 'image/svg+xml', body: still('red') }));
  await page.route('**/api/preview', (route) => route.fulfill({ json: { image: swapImage, faces: [] } }));
  await openStudio(page);
  await page.getByTestId('mode-compare').click();
  const slider = page.getByRole('slider', { name: 'Compare wipe' });
  await slider.press('Home');
  await expect(slider).toHaveAttribute('aria-valuenow', '0');
  const swap = page.getByAltText('Swapped frame');
  const { x, y, width, height } = await swap.boundingBox();
  await page.mouse.move(x + width * 0.25, y + height * 0.5);
  const download = page.waitForEvent('download');
  await page.getByTestId('pv-snap').click();
  const png = await readFile(await (await download).path());
  const rgb = await page.evaluate(async (url) => {
    const bmp = await createImageBitmap(await (await fetch(url)).blob());
    const ctx = new OffscreenCanvas(1, 1).getContext('2d');
    ctx.drawImage(bmp, 0, 0, 1, 1);
    return Array.from(ctx.getImageData(0, 0, 1, 1).data);
  }, `data:image/png;base64,${png.toString('base64')}`);
  expect(rgb).toEqual([0, 0, 255, 255]);
});
