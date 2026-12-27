import { test, expect, PNG_1X1 } from './fixtures';

const png = { name: 'face.png', mimeType: 'image/png', buffer: PNG_1X1 };

test('Editor file tools accept a dropped file and preview it before processing', async ({ page, v3 }) => {
  await page.goto('#/editor', { waitUntil: 'domcontentloaded' });
  await page.getByRole('tab', { name: 'File tools' }).click();
  await page.locator('.ed-tools').evaluate((element, encoded) => {
    const transfer = new DataTransfer();
    const bytes = Uint8Array.from(atob(encoded), (character) => character.charCodeAt(0));
    transfer.items.add(new File([bytes], 'dropped.png', { type: 'image/png' }));
    element.dispatchEvent(new DragEvent('drop', { bubbles: true, cancelable: true, dataTransfer: transfer }));
  }, PNG_1X1.toString('base64'));
  await expect(page.getByAltText('Selected file')).toBeVisible();
  expect(v3.errors).toEqual([]);
});

test('Face Manager sends the chosen detector and restore option to the builder', async ({ page, v3 }) => {
  await page.route((u) => u.pathname === '/api/meta', (r) => r.fulfill({ json: { detector_engines: ['scrfd', 'retinaface'] } }));
  await page.route((u) => u.pathname === '/api/facemgr/add', (r) => r.fulfill({ json: { faces: [], scores: [], meta: [] } }));
  await page.goto('#/faces', { waitUntil: 'domcontentloaded' });
  await page.getByRole('tab', { name: 'Faceset builder' }).click();
  await page.getByLabel('Detector').selectOption('retinaface');
  await page.getByLabel('Restore faces').check();
  const request = page.waitForRequest((r) => r.url().endsWith('/api/facemgr/add'));
  await page.getByLabel('Add face images or a clip').setInputFiles(png);
  const authorization = page.getByRole('alertdialog');
  const authorize = authorization.getByRole('button', { name: 'Authorize' });
  await expect(authorization).toBeVisible();
  await expect(authorize).toBeEnabled();
  await authorize.click();
  await expect(authorization).toBeHidden();
  const body = (await request).postData() || '';
  expect(body).toContain('retinaface');
  expect(body).toMatch(/name="restore"\r\n\r\ntrue/);
  expect(v3.errors).toEqual([]);
});

test('Face Manager supports click, Shift, and Ctrl selection in the builder', async ({ page, v3 }) => {
  const face = `data:image/png;base64,${PNG_1X1.toString('base64')}`;
  await page.route((u) => u.pathname === '/api/facemgr/remove', (r) => r.fulfill({ json: { faces: [face, face], scores: [0.9, 0.8], meta: [{}, {}] } }));
  await page.goto('#/faces', { waitUntil: 'domcontentloaded' });
  await page.getByRole('tab', { name: 'Faceset builder' }).click();
  await expect(page.getByAltText('Builder face 2')).toBeVisible();
  const preview = page.getByRole('region', { name: 'Selected builder face 1' });
  await expect(preview).toBeVisible();
  await preview.getByRole('button', { name: 'Zoom in' }).click();
  await expect(preview.getByRole('button', { name: 'Fit to view' })).toHaveText('125%');
  await page.getByAltText('Builder face 1').click();
  await expect(page.getByText('1 of 2 selected')).toBeVisible();
  await page.getByAltText('Builder face 2').click({ modifiers: ['Shift'] });
  await expect(page.getByText('2 of 2 selected')).toBeVisible();
  await page.getByAltText('Builder face 1').click({ modifiers: ['Control'] });
  await expect(page.getByText('1 of 2 selected')).toBeVisible();
  expect(v3.errors).toEqual([]);
});

test('Settings health checks show engine hardware and resource headroom', async ({ page, v3 }) => {
  await page.route((u) => u.pathname === '/api/system/hardware', (r) => r.fulfill({ json: { available: true, gpu_name: 'Parity GPU', cuda_available: true, cuda_version: '12.8', tensorrt_available: true, tensorrt_version: '10.0', nvdec_available: true, nvenc_available: true } }));
  await page.route((u) => u.pathname === '/api/system/telemetry', (r) => r.fulfill({ json: { gpu: 'Parity GPU', vram_total: 12, vram_used: 4, ram_total: 32, ram_available: 20, swap_total: 8, swap_percent: 2, disk_total: 100, disk_free: 80, fallbacks: { total: 0, sites: [] } } }));
  await page.goto('#/settings', { waitUntil: 'domcontentloaded' });
  await page.getByRole('tab', { name: 'Machine' }).click();
  await expect(page.getByRole('heading', { name: 'Health checks' })).toBeVisible();
  await expect(page.getByRole('table', { name: 'Machine health checks' }).getByRole('cell', { name: 'Parity GPU' })).toBeVisible();
  await expect(page.getByRole('table', { name: 'Machine health checks' }).getByRole('cell', { name: 'VRAM headroom' })).toBeVisible();
  expect(v3.errors).toEqual([]);
});

test('Settings stage engine edits until Save unless apply-as-you-change is enabled', async ({ page, v3 }) => {
  await page.goto('#/settings', { waitUntil: 'domcontentloaded' });
  const threads = page.getByLabel('Max threads');
  await threads.fill('21');
  await threads.press('Enter');
  await expect(page.getByText('1 staged change')).toBeVisible();
  expect(v3.posted('/api/settings')).toBe(false);
  const saved = page.waitForRequest((r) => r.url().endsWith('/api/settings') && r.method() === 'POST');
  await page.getByRole('button', { name: /Save settings/ }).click();
  expect((await saved).postDataJSON()).toMatchObject({ max_threads: 21 });
  expect(v3.errors).toEqual([]);
});

test('Settings only enables storage deletion for items the engine marks safe', async ({ page, v3 }) => {
  await page.route((u) => u.pathname === '/api/storage', (r) => r.fulfill({ json: {
    schema_version: 1, project_root: 'C:/roop', active_work: false, active_reasons: [], deletion_policy: 'safe only', categories: [],
    items: [
      { id: 'safe', path: 'cache/safe.bin', relative_path: 'cache/safe.bin', category: 'cache', classification: 'SAFE_TO_DELETE', reason: 'Regenerable cache', regenerable: true, referenced: false, reference_count: 0, size_bytes: 100, is_directory: false, evidence: '' },
      { id: 'review', path: 'cache/review.bin', relative_path: 'cache/review.bin', category: 'cache', classification: 'REVIEW_BEFORE_DELETE', reason: 'Needs review', regenerable: false, referenced: false, reference_count: 0, size_bytes: 100, is_directory: false, evidence: '' },
    ],
  } }));
  await page.goto('#/settings?tab=storage', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Scan storage' }).click();
  const safe = page.getByRole('row').filter({ hasText: 'cache/safe.bin' });
  const review = page.getByRole('row').filter({ hasText: 'cache/review.bin' });
  await expect(safe.getByRole('button', { name: 'Delete' })).toBeEnabled();
  await expect(review.getByRole('button', { name: 'Delete' })).toBeDisabled();
  expect(v3.errors).toEqual([]);
});

test('Settings keep staged edits across tabs and after a refused save; Ctrl+S saves', async ({ page, v3 }) => {
  let refuse = true;
  await page.route((u) => u.pathname === '/api/settings', (r) => (r.request().method() === 'POST' && refuse ? r.fulfill({ status: 422, json: { detail: 'max_threads is out of range' } }) : r.fallback()));
  await page.goto('#/settings', { waitUntil: 'domcontentloaded' });
  const threads = page.getByRole('spinbutton', { name: 'Max threads' });
  await threads.fill('17');
  await threads.press('Enter');
  await page.getByRole('tab', { name: 'Machine' }).click();
  await page.getByRole('tab', { name: 'Configuration' }).click();
  await expect(threads).toHaveValue('17');
  await page.getByRole('button', { name: /Save settings/ }).click();
  await expect(page.getByText(/Could not save settings/).first()).toBeVisible();
  await expect(page.getByText('1 staged change')).toBeVisible();
  refuse = false;
  const saved = page.waitForRequest((r) => r.url().endsWith('/api/settings') && r.method() === 'POST');
  await page.keyboard.press('Control+s');
  expect((await saved).postDataJSON()).toMatchObject({ max_threads: 17 });
  await expect(page.getByText('1 staged change')).toHaveCount(0);
  await page.keyboard.press('Control+f');
  await expect(page.getByLabel('Search settings')).toBeFocused();
  // The refused save is the only error allowed.
  expect(v3.errors.splice(0).filter((e) => !e.includes('status of 422'))).toEqual([]);
});

test('Face Manager shows what is left when removing several faces fails half way', async ({ page, v3 }) => {
  const face = `data:image/png;base64,${PNG_1X1.toString('base64')}`;
  let left = 3;
  await page.route((u) => u.pathname === '/api/facemgr/remove', (r) => {
    if ((r.request().postDataJSON() as { index: number }).index >= 0) {
      if (left === 2) return r.fulfill({ status: 500, json: { detail: 'stopped' } });
      left -= 1;
    }
    return r.fulfill({ json: { faces: Array(left).fill(face), scores: Array(left).fill(0.9), meta: Array(left).fill({}) } });
  });
  await page.goto('#/faces', { waitUntil: 'domcontentloaded' });
  await page.getByRole('tab', { name: 'Faceset builder' }).click();
  await page.getByRole('button', { name: 'Select all' }).click();
  await page.getByRole('button', { name: 'Remove selected' }).click();
  const removal = page.getByRole('alertdialog');
  const remove = removal.getByRole('button', { name: 'Remove' });
  await expect(removal).toBeVisible();
  await expect(remove).toBeEnabled();
  await remove.click();
  await expect(removal).toBeHidden();
  await expect(page.getByText(/Face set operation failed/)).toBeVisible();
  await expect(page.getByAltText(/^Builder face/)).toHaveCount(2);
  expect(v3.errors.splice(0).filter((e) => !e.includes('status of 500'))).toEqual([]);
});

test('History queues a re-render of the open run with R', async ({ page, v3 }) => {
  await page.goto('#/history', { waitUntil: 'domcontentloaded' });
  await page.locator('.history-row button').first().click();
  const queued = page.waitForRequest((r) => r.url().endsWith('/api/queue/add'), { timeout: 10_000 });
  await page.keyboard.press('r');
  await queued;
  await expect(page.getByText(/Queued “/).first()).toBeVisible();
  expect(v3.errors).toEqual([]);
});
