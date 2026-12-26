import { expect, test } from './fixtures';
import { HOST_TEST_IDS } from './names';

async function dismissConsent(page: import('@playwright/test').Page): Promise<void> {
  const cancel = page.getByTestId('two-step-cancel');
  if (await cancel.waitFor({ state: 'visible', timeout: 1000 }).then(() => true, () => false)) await cancel.click();
}

test('Studio compare options restore blend, difference, wipe direction and guides', async ({ page }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await dismissConsent(page);
  await expect(page.getByTestId(HOST_TEST_IDS.viewport)).toBeVisible();
  const viewport = page.locator('.viewport').first();
  const zoom = page.getByLabel('Zoom percent');
  const flicker = page.getByRole('button', { name: 'Flicker' });
  await viewport.hover();
  await page.keyboard.down('\\');
  await expect(viewport).toHaveAttribute('data-peeking-original', 'true');
  await page.keyboard.up('\\');
  await expect(viewport).toHaveAttribute('data-peeking-original', 'false');
  await expect(flicker).toBeVisible();
  await flicker.click();
  await expect(flicker).toHaveAttribute('aria-pressed', 'true');
  await flicker.click();
  await page.getByRole('button', { name: 'Compare', exact: true }).click();
  await page.getByRole('button', { name: 'View options' }).click();
  await zoom.fill('200');
  await page.getByRole('button', { name: 'Set zoom' }).click();
  await expect(page.locator('.viewport__zoom')).toHaveText('200%');
  await page.locator('body').hover({ position: { x: 1, y: 1 } });
  await page.evaluate(() => { if (document.activeElement instanceof HTMLElement) document.activeElement.blur(); });
  await page.keyboard.down('0');
  await expect(page.locator('.viewport__zoom')).toHaveText('200%');
  await page.keyboard.up('0');
  await page.getByRole('button', { name: '400%', exact: true }).click();
  await expect(page.locator('.viewport__zoom')).toHaveText('400%');
  await page.getByLabel('Compare as').selectOption('blend');
  await expect(page.getByLabel('Blend amount')).toBeVisible();
  await expect(viewport).toHaveAttribute('data-compare-style', 'blend');
  await page.getByLabel('Compare as').selectOption('diff');
  await expect(viewport).toHaveAttribute('data-compare-style', 'diff');
  await page.getByLabel('Compare as').selectOption('wipe');
  await page.getByLabel('Wipe direction').selectOption('horizontal');
  await expect(page.locator('.viewport__wipe--horizontal')).toBeVisible();
  await page.getByLabel('Rule of thirds').check();
  await expect(page.locator('.viewport__guide-thirds')).toBeVisible();
  await page.getByLabel('Aspect frame').selectOption('2.39:1');
  await expect(page.locator('.viewport__aspect')).toBeVisible();
  await page.getByLabel('Scope view').selectOption('vector');
  await page.getByLabel('Scope source').selectOption('orig');
  await page.getByRole('button', { name: 'Scopes' }).click();
  await expect(page.getByLabel('Vectorscope for original picture')).toBeVisible();
  await page.getByLabel('Backdrop').selectOption('checker');
  await expect(viewport).toHaveAttribute('data-backdrop', 'checker');
});

test('Batch Shift-click selects a contiguous range of jobs', async ({ page }) => {
  const jobs = ['Parity A', 'Parity B', 'Parity C'].map((label, index) => ({
    label,
    target_name: `Clip ${index + 1}`,
    target_media_id: `target-${index + 1}`,
    source_index: 0,
    source_name: 'Source',
    payload: {},
  }));
  const response = await page.request.post('/api/queue/add_batch', { data: { jobs } });
  expect(response.ok()).toBe(true);
  await page.goto('#/batch', { waitUntil: 'domcontentloaded' });
  const first = page.getByRole('checkbox', { name: 'Select Parity A' });
  const last = page.getByRole('checkbox', { name: 'Select Parity C' });
  await first.click();
  await last.click({ modifiers: ['Shift'] });
  await expect(page.getByText('3 selected')).toBeVisible();
});

test('Live keeps mirror display-only, refreshes capture targets and blocks audio without a device', async ({ page }) => {
  let sourceCalls = 0;
  await page.route((url) => url.pathname === '/api/livecam/audio/devices', (route) => route.fulfill({ json: { devices: [
    { index: 2, name: 'Mock microphone', max_input_channels: 1, max_output_channels: 0, default_samplerate: 48000 },
    { index: 3, name: 'Mock output', max_input_channels: 0, max_output_channels: 2, default_samplerate: 48000 },
  ] } }));
  await page.route((url) => url.pathname === '/api/livecam/sources', (route) => {
    sourceCalls += 1;
    return route.fulfill({ json: { webcams: [], monitors: [{ id: 'screen-1', kind: 'monitor', name: 'Mock screen' }], windows: [{ id: 'window-1', kind: 'window', name: 'Mock window' }] } });
  });
  await page.route((url) => url.pathname === '/api/livecam/status', (route) => route.fulfill({ json: { active: false } }));
  await page.goto('#/live', { waitUntil: 'domcontentloaded' });
  await expect(page.getByText('Browser preview', { exact: true })).toBeVisible();
  const mirror = page.getByRole('switch', { name: 'Mirror preview' });
  await mirror.click();
  await expect(mirror).toHaveAttribute('aria-checked', 'true');
  await expect(page.getByTestId('LiveViewportHost')).toHaveAttribute('data-mirror', 'true');
  await page.getByLabel('Source type').selectOption('monitor');
  await page.getByRole('button', { name: 'Refresh', exact: true }).click();
  await expect.poll(() => sourceCalls).toBeGreaterThan(1);
  await page.getByRole('switch', { name: 'Pass audio through' }).click();
  await expect(page.getByText(/Select a microphone or output device to enable audio/)).toBeVisible();
  await page.getByLabel('Microphone').selectOption('2');
  await expect(page.getByText(/Select a microphone or output device to enable audio/)).toHaveCount(0);
});
