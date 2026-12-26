// The screens beyond the studio: batch queue, faceset library, models, outputs, face manager,
// editor, history and settings.
import { test, expect, openScreen, readyStudio, stopEverything, ENGINE_SHAPES } from './fixtures.js';

test.afterEach(async ({ page }) => { await stopEverything(page); });

test('batch: "Add current setup" queues a job, and the queue starts and stops', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('dock-batch').click();
  await expect(page.getByTestId('batch')).toBeVisible();
  await page.waitForTimeout(800);
  const before = await page.getByTestId('queue-job').count();
  await page.getByTestId('batch-add-current').click();
  await expect(page.getByTestId('queue-job')).toHaveCount(before + 1);

  await expect(page.getByTestId('queue-start')).toBeEnabled();
  await page.getByTestId('queue-start').click();
  await expect.poll(() => v2.posted('/api/queue/start')).toBe(true);
  if (await page.getByTestId('queue-stop').count()) {
    await page.getByTestId('queue-stop').click();
    await expect.poll(() => v2.posted('/api/queue/stop')).toBe(true);
  }
  expect(v2.errors).toEqual([]);
});

test('library: lists the engine\'s facesets and Load sends the file name', async ({ page, v2 }) => {
  await openScreen(page, 'library');
  const cards = page.locator('[data-testid="library-grid"] article');
  await expect(cards).toHaveCount(ENGINE_SHAPES.library.entries.length);
  await expect(cards.first()).toContainText('ava');
  await expect(cards.first()).toContainText('4 faces');
  await cards.first().hover();
  await page.getByTestId('library-load').first().click();
  await expect.poll(() => v2.bodiesOf('/api/faceset/library/load')[0]).toEqual({ filename: 'ava.fsz' });
  expect(v2.errors).toEqual([]);
});

test('cast: the faceset library opens inline and loads a faceset without leaving the Studio', async ({ page, v2 }) => {
  await openScreen(page, 'studio');
  const cast = page.getByTestId('cast');
  await expect(cast.getByTestId('cast-library-list')).toHaveCount(0);       // folded: nothing fetched yet
  await cast.getByTestId('cast-library-toggle').click();
  const entries = cast.getByTestId('cast-library-entry');
  await expect(entries).toHaveCount(ENGINE_SHAPES.library.entries.length);
  await expect(entries.first()).toContainText('ava');
  await entries.first().click();
  await expect.poll(() => v2.bodiesOf('/api/faceset/library/load')[0]).toEqual({ filename: 'ava.fsz' });
  await expect(page.getByTestId('studio')).toBeVisible();                     // still in the Studio
  // the strip stays open across a reload
  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(page.getByTestId('cast').getByTestId('cast-library-entry')).toHaveCount(ENGINE_SHAPES.library.entries.length);
  expect(v2.errors).toEqual([]);
});

test('library: search filters by name', async ({ page }) => {
  await openScreen(page, 'library');
  await page.getByLabel('Search the library').fill('rhy');
  await expect(page.locator('[data-testid="library-grid"] article')).toHaveCount(1);
  await expect(page.locator('[data-testid="library-grid"] article')).toContainText('rhythm');
});

test('library: editing a name does not invoke the grid’s bulk shortcuts', async ({ page, v2 }) => {
  await openScreen(page, 'library');
  const grid = page.getByTestId('library-grid');
  await grid.getByRole('checkbox', { name: 'Select ava', exact: true }).click();
  await grid.getByRole('button', { name: 'Rename rhythm', exact: true }).click();
  const name = grid.getByRole('textbox', { name: 'New name' });
  await name.press('Control+a');
  await name.press('Delete');
  await expect(name).toHaveValue('');
  await expect(grid.getByRole('checkbox', { name: 'Select ava', exact: true })).toHaveAttribute('aria-checked', 'true');
  await expect(grid.getByRole('checkbox', { name: 'Select rhythm', exact: true })).toHaveAttribute('aria-checked', 'false');
  expect(v2.posted('/api/faceset/library/delete')).toBe(false);
});

test('models: every family /api/meta lists, and the integrity of each file on disk', async ({ page, v2 }) => {
  await openScreen(page, 'models');
  const meta = await (await page.request.get('/api/meta')).json();
  for (const [key, list] of Object.entries({
    swap_model: 'swap_models', selected_enhancer: 'enhancers', mask_engine: 'mask_engines', mask_engine_2: 'mask_engines',
    detector_engine: 'detector_engines', recognizer: 'recognizers', restoration_mode: 'restoration_modes',
    color_transfer_mode: 'color_transfer_modes', subsample_upscale: 'upscale', sam2_model_size: 'sam2_model_sizes',
    lipsync_model: 'lipsync_models',
  })) {
    const shown = await page.getByTestId(`family-${key}`).locator('button span[title]').evaluateAll((spans) => spans.map((span) => span.title));
    expect(shown, key).toEqual(meta[list]);
  }
  await page.getByTestId('family-lipsync_model').getByRole('button', { name: 'musetalk' }).click();
  await expect.poll(() => v2.bodiesOf('/api/settings')).toContainEqual({ lipsync_model: 'musetalk' });
  const integrity = page.getByTestId('integrity');
  const okCount = ENGINE_SHAPES.integrity.files.filter((f) => f.status === 'ok').length;
  await expect(integrity).toContainText(`${okCount}/${ENGINE_SHAPES.integrity.files.length} verified`);
  for (const f of ENGINE_SHAPES.integrity.files) await expect(integrity).toContainText(f.file);
  await page.getByRole('searchbox', { name: 'Filter model files' }).fill('no-matching-model');
  await expect(integrity).toContainText('No model files match.');
  expect(v2.errors).toEqual([]);
});

test('outputs renders without an error', async ({ page, v2 }) => {
  await openScreen(page, 'outputs');
  await expect(page.getByTestId('screen-error')).toHaveCount(0);
  expect(v2.errors).toEqual([]);
});

test('outputs: a filename with a hash opens the exact listed image', async ({ page }) => {
  const name = 'tést #1.PNG';
  await page.route('**/api/output', (route) => route.fulfill({
    json: { files: [{ name, kind: 'image', url: `/outputs/${name}`, size: 100 }] },
  }));
  await openScreen(page, 'outputs');
  const card = page.getByTestId('output-card').filter({ hasText: name });
  await expect(card.locator('img')).toHaveAttribute('src', `/outputs/${encodeURIComponent(name)}`);
});

test('live: a rejected stop leaves the active session visible', async ({ page }) => {
  await page.route('**/api/livecam/status', (route) => route.fulfill({
    json: { active: true, stats: { frames: 10, budget_exceeded: 0, keyframes: 1 } },
  }));
  await page.route('**/api/livecam/stop', (route) => route.fulfill({
    status: 409, json: { message: 'Camera stop was refused' },
  }));
  await openScreen(page, 'live');
  const phase = page.getByTestId('live-phase');
  await expect(phase).toHaveText('LIVE');
  await page.getByTestId('live-stop').click();
  await expect(page.locator('.toast').filter({ hasText: 'Camera stop was refused' })).toBeVisible();
  await expect(phase).toHaveText('LIVE');
  await expect(page.locator('.toast').filter({ hasText: 'Live camera stopped' })).toHaveCount(0);
});

test('face manager: builder, radar and morph lab; two picks blend two identities', async ({ page, v2 }) => {
  await openScreen(page, 'faces');
  await expect(page.locator('[data-testid="facemgr-builder"], [data-testid="facemgr-radar"], [data-testid="facemgr-morph"]')).toHaveCount(3);
  const candidates = page.locator('[data-testid="facemgr-morph"] .tile');
  test.skip((await candidates.count()) < 2, 'the mock offers fewer than two morph candidates');
  await candidates.nth(0).click();
  await candidates.nth(1).click();
  await expect.poll(() => v2.posted('/api/facemgr/morph/blend')).toBe(true);
  expect(v2.errors).toEqual([]);
});

test('editor: transform, enhance and faceset builder link', async ({ page, v2 }) => {
  await openScreen(page, 'editor');
  await expect(page.locator('[data-testid="editor-transform"], [data-testid="editor-enhance"], [data-testid="editor-faceset-link"]')).toHaveCount(3);
  expect(v2.errors).toEqual([]);
});

test('history: lists runs, and two ticked runs open the settings compare', async ({ page, v2 }) => {
  await openScreen(page, 'history');
  const runs = page.locator('[data-testid="history-list"] li');
  expect(await runs.count()).toBeGreaterThan(0);
  test.skip((await runs.count()) < 2, 'the mock has one run');
  await page.locator('[data-testid="history-list"] input[type=checkbox]').nth(0).check();
  await page.locator('[data-testid="history-list"] input[type=checkbox]').nth(1).check();
  await expect(page.getByTestId('history-compare')).toHaveCount(1);
  expect(v2.errors).toEqual([]);
});

test('settings: renders every UI setting from the schema, and search filters the panels', async ({ page, v2 }) => {
  await openScreen(page, 'settings');
  const controls = page.locator('[data-testid="settings"] .panel .field-label, [data-testid="settings"] .panel [role=switch]');
  expect(await controls.count()).toBeGreaterThanOrEqual(80);
  const panels = page.locator('[data-testid="settings"] .panel');
  const all = await panels.count();
  await page.getByTestId('settings-search').fill('thread');
  await expect.poll(() => panels.count()).toBeLessThan(all);
  expect(await panels.count()).toBeGreaterThanOrEqual(1);
  expect(v2.errors).toEqual([]);
});

test('settings: a rejected save preserves the draft and a retry waits for confirmation', async ({ page }) => {
  let reply;
  const pending = new Promise((resolve) => { reply = resolve; });
  await page.route('**/api/settings', async (route) => {
    if (route.request().method() !== 'POST') return route.fallback();
    if (route.request().postDataJSON().max_threads === 0) {
      return route.fulfill({ status: 400, json: { message: 'Max threads must be positive' } });
    }
    await pending;
    return route.fulfill({ json: { ok: true } });
  });
  await openScreen(page, 'settings');
  const threads = page.getByLabel('Max threads', { exact: true });
  const original = await threads.inputValue();
  const corrected = original === '17' ? '18' : '17';
  const save = page.getByTestId('settings-save');
  const bar = page.getByTestId('settings-savebar');
  await threads.fill('0');
  await save.click();
  await expect(page.locator('.toast').filter({ hasText: 'Max threads must be positive' })).toBeVisible();
  await expect(threads).toHaveValue('0');
  await expect(bar).toContainText('1 unsaved change');
  await expect(page.locator('.toast').filter({ hasText: /^Saved 1 setting/ })).toHaveCount(0);

  await threads.fill(corrected);
  try {
    await save.click();
    await expect(save).toHaveText('Saving…');
    await expect(bar).toBeVisible();
    await expect(page.locator('.toast').filter({ hasText: /^Saved 1 setting/ })).toHaveCount(0);
  } finally {
    reply();
  }
  await expect(bar).toHaveCount(0);
  await expect(page.locator('.toast').filter({ hasText: /^Saved 1 setting/ })).toBeVisible();
  await openScreen(page, 'models');
  await openScreen(page, 'settings');
  await expect(threads).toHaveValue(corrected);
});

test('settings tabs follow browser history and a bare Settings URL opens Engine', async ({ page }) => {
  await openScreen(page, 'settings');
  const tuning = page.getByTestId('settings-tab-tuning');
  const system = page.getByTestId('settings-tab-system');
  await tuning.click();
  await expect(page).toHaveURL(/#\/settings\?tab=tuning$/);
  await system.click();
  await expect(system).toHaveAttribute('aria-selected', 'true');
  await page.goBack();
  await expect(tuning).toHaveAttribute('aria-selected', 'true');
  await page.getByTestId('dock-settings').click();
  await expect(page.getByTestId('settings-tab-engine')).toHaveAttribute('aria-selected', 'true');
});
