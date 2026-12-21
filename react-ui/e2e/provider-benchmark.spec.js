import { expect, test } from '@playwright/test';

test('provider benchmark mock starts and returns its marked sample matrix', async ({ request }) => {
  const start = await request.post('/api/settings/benchmark_threads', { data: { profile: 'providers' } });
  expect(start.ok()).toBeTruthy();
  expect(await start.json()).toMatchObject({ status: 'started', profile: 'providers' });

  const status = await request.get('/api/settings/benchmark_status');
  const result = await status.json();
  expect(status.ok()).toBeTruthy();
  expect(result).toMatchObject({ running: false, profile: 'providers' });
  expect(result.mock_sample).toBe(true);
  expect(result.logs[0]).toContain('Mock sample only');
  expect(result.result.provider_matrix.stages.length).toBeGreaterThan(0);
});

test('provider benchmark panel labels the completed fixture as a mock sample', async ({ page }) => {
  await page.goto('/#/processing');
  const panel = page.getByTestId('provider-benchmark');
  await panel.locator('summary').click();
  await panel.getByRole('button', { name: 'Benchmark Pipeline Providers' }).click();
  await expect(panel).toContainText('Mock sample from the checked-in RTX 4070 fixture');
  await expect(panel).toContainText('not measurements from this device');
});

test('provider benchmark mock cancellation is reflected by the status route', async ({ request }) => {
  const cancel = await request.post('/api/settings/benchmark_cancel', { data: {} });
  expect(cancel.ok()).toBeTruthy();
  expect(await cancel.json()).toMatchObject({ status: 'cancelled' });

  const status = await request.get('/api/settings/benchmark_status');
  expect(await status.json()).toMatchObject({ running: false, status_msg: 'Cancelled', result: null });
});

test('provider benchmark mock rejects a profile without a matching sample', async ({ request }) => {
  const response = await request.post('/api/settings/benchmark_threads', { data: { profile: 'full' } });
  expect(response.status()).toBe(400);
  expect(await response.json()).toMatchObject({ message: 'The mock server only has a provider benchmark sample.' });
});
