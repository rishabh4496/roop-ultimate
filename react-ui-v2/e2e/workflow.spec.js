// P5E: what can run, what is running, what needs a look, and what stopped - each told from the engine's own answers.
import { readFile } from 'node:fs/promises';
import { test, expect, openScreen, readyStudio, stopEverything } from './fixtures.js';

test('Model Center says what the current setup can run, why a choice cannot, and which file it needs', async ({ page, v2 }) => {
  await openScreen(page, 'model-center');
  const setup = page.getByTestId('model-center-setup');
  await expect(setup).toContainText('Swapper');
  await expect(setup).toContainText('Output signing');
  await expect(setup.getByRole('status')).toContainText('not fully checked');
  const swap = page.getByTestId('model-center-swap_model');
  const blocked = swap.locator('.mc-choice', { hasText: 'simswap_256.onnx: rights not approved' });
  await expect(blocked).toContainText('cannot run');
  await blocked.locator('summary').click();
  await expect(blocked).toContainText('licence not approved');
  await expect(blocked).toContainText('sha256 bbbb');
  // A choice the engine says nothing about is not called ready.
  await expect(swap.locator('.mc-choice', { hasText: 'uniface' })).toContainText('not checked');

  await page.getByRole('searchbox', { name: 'Find a model or file' }).fill('gpen_bfr_1024');
  await expect(page.locator('[data-testid^="model-center-"] .mc-choice summary')).toHaveCount(1);
  await page.getByRole('button', { name: 'Ready', exact: true }).click();
  await expect(page.getByText('No model matches.')).toBeVisible();
  expect(v2.errors).toEqual([]);
});

test('a setup whose every part is installed says so, in the colour of ready', async ({ page }) => {
  const meta = await (await page.request.get('/api/meta')).json();
  const ready = (list) => (meta[list] || []).map((name) => ({ name, state: 'ready', reason: '', files: [] }));
  await page.route((u) => u.pathname === '/api/models/engines', (r) => r.fulfill({ json: { swap_engines: ready('swap_models'), families: {
    selected_enhancer: ready('enhancers'), mask_engine: ready('mask_engines'), detector_engine: ready('detector_engines'), recognizer: ready('recognizers') } } }));
  await openScreen(page, 'model-center');
  const setup = page.getByTestId('model-center-setup');
  await expect(setup.getByRole('status')).toHaveText('Everything your current setup needs is installed');
  const green = await setup.locator('.mc-choice[data-state="ready"] .mc-state').first().evaluate((e) => getComputedStyle(e).color);
  await expect(setup.getByRole('status')).toHaveCSS('color', green);
});

test('a setup that cannot run, or cannot be signed, is not called ready', async ({ page }) => {
  await page.route((u) => u.pathname === '/api/provenance/receipt', (r) => r.fulfill({ json: { status: 'unavailable', reason: 'the Python package rfc8785 that signs outputs is not installed' } }));
  await openScreen(page, 'model-center');
  const setup = page.getByTestId('model-center-setup');
  await expect(setup.getByRole('status')).toContainText('of your current setup cannot run');
  await expect(setup).toContainText('rfc8785');
});

test('Models: a model that cannot run is marked, and pressing it changes nothing', async ({ page, v2 }) => {
  await openScreen(page, 'models');
  const tile = page.getByTestId('family-swap_model').locator('button[data-state="unavailable"]').first();
  await expect(tile).toContainText('cannot run here');
  await tile.click({ force: true });
  await expect(page.getByText('cannot run on this PC').first()).toBeVisible();
  expect(v2.posted('/api/settings')).toBe(false);
  await expect(tile).toHaveAttribute('aria-pressed', 'false');
});

test('Models: a verified file without an approved licence is not called missing', async ({ page }) => {
  await page.route((u) => u.pathname === '/api/models/integrity', (r) => r.fulfill({ json: { phase: 'degraded', message: 'x', busy: false, files: [
    { file: 'held.onnx', family: 'swap', required: true, status: 'missing', integrity_status: 'verified', admission_status: 'blocked', usable: false, bytes_total: 10 },
    { file: 'mine.onnx', family: 'swap', required: true, status: 'ok', integrity_status: 'verified', admission_status: 'owner_local', usable: true, bytes_total: 10 },
  ] } }));
  await openScreen(page, 'models');
  const disk = page.getByTestId('integrity');
  await expect(disk.locator('[data-status="blocked"]')).toContainText('licence not approved');
  await expect(disk.locator('[data-status="missing"]')).toHaveCount(0);
  await expect(disk.locator('[data-status="ok"]')).toContainText('approved for this PC only');
});

test('Outputs shows the render that is running, and nothing when none is', async ({ page, v2 }) => {
  await openScreen(page, 'outputs');
  await expect(page.getByTestId('render-observatory')).toHaveCount(0);
  await readyStudio(page, v2);
  await page.getByTestId('run-start').click();
  await expect.poll(() => v2.posted('/api/swap')).toBe(true);
  await page.getByTestId('dock-outputs').click();
  const seen = page.getByTestId('render-observatory');
  await expect(seen.getByRole('listitem')).toHaveCount(4);
  await expect(seen).toContainText('Running for');
  await stopEverything(page);
  await expect(seen).toHaveCount(0, { timeout: 20_000 });
});

test('Review lists the frames left alone, opens one in the Studio, and saves a report without names', async ({ page, v2 }) => {
  await openScreen(page, 'studio');
  const name = await page.evaluate(async () => (await (await fetch('/api/state')).json()).targets.find((t) => t.frames > 60)?.name);
  expect(name, 'the demo has a clip').toBeTruthy();
  await page.route((u) => u.pathname === '/api/quality/exceptions', (r) => r.fulfill({ json: { videos: [{ video: name, first_frame: 1, frames: 60, outcome: { swapped: 48, no_face: 2 }, frames_by_source: { 0: 48 },
    exceptions: [{ status: 'OCCLUSION', reason: 'the face was covered', track: 3, frames: 10, ranges: [[21, 30]], start_s: 0.7 }], identity_verified: false }] } }));
  await openScreen(page, 'outputs');
  const desk = page.getByTestId('review-desk');
  await expect(desk.getByTestId('review-video')).toContainText('48 of 60 frames swapped');
  await expect(desk.getByTestId('review-exception')).toContainText('Left alone in 10 frames: the face was covered');

  const [file] = await Promise.all([page.waitForEvent('download'), desk.getByRole('button', { name: 'Save report' }).click()]);
  const text = await readFile(await file.path(), 'utf8');
  const report = JSON.parse(text);
  expect(report.last_render[0].exceptions[0].ranges).toEqual([[21, 30]]);
  expect(report.identity_verified).toBe(false);
  expect(text).not.toContain(name);
  expect(text).not.toMatch(/[A-Z]:[\\/]/);

  await desk.getByRole('button', { name: 'frames 21–30' }).click();
  await expect(page.getByTestId('studio')).toBeVisible();
  await expect(page.getByRole('slider', { name: 'Timeline' })).toHaveAttribute('aria-valuenow', '21');
  expect(v2.errors).toEqual([]);
});

test('Outputs points at renders that stopped early, with the reason one cannot be resumed', async ({ page }) => {
  await page.route((u) => u.pathname === '/api/projects', (r) => r.fulfill({ json: { projects: [
    { id: 'a', name: 'one.mp4', state: 'RECOVERABLE', recoverable: true, next_frame: 481, updated_at: 1, validation_errors: [] },
    { id: 'b', name: 'two.mp4', state: 'INTERRUPTED', recoverable: false, updated_at: 1, validation_errors: ['the swap model changed'] },
  ] } }));
  await openScreen(page, 'outputs');
  const desk = page.getByTestId('recovery-desk');
  await expect(desk).toContainText('can be resumed from frame 481');
  await expect(desk).toContainText('the swap model changed');
  await desk.getByRole('link', { name: 'Open Projects' }).click();
  await expect(page.getByTestId('projects')).toBeVisible();
});

test('the viewer checks a file on disk and says what it is, or that it is unverified', async ({ page }) => {
  await openScreen(page, 'outputs');
  await page.getByRole('button', { name: 'View interview_swapped_final.mp4' }).click();
  const check = page.getByTestId('output-check');
  await check.getByRole('button', { name: 'Check this file' }).click();
  await expect(check).toContainText('Unchanged since it was made here');
  await expect(check).toContainText('h264');
  await expect(check).toContainText('aac');
  await page.route((u) => u.pathname === '/api/provenance/verify', (r) => r.fulfill({ json: { status: 'MISSING', manifest: null, media: null } }));
  await check.getByRole('button', { name: 'Check again' }).click();
  await expect(check).toContainText('Unverified: it has no receipt');
  await expect(check).toContainText('the engine could not read it');
});

test('the terminal finds lines and copies them without folders or file names', async ({ page, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  await page.route('**/api/progress', async (route) => {
    const res = await route.fetch();
    await route.fulfill({ json: { ...(await res.json()), log: [{ t: '10:00:00', seq: 901, msg: 'Processing C:\\clips\\ana smith.mp4', category: 'render' }, { t: '10:00:01', seq: 902, msg: 'GPU ready', category: 'gpu' }] } });
  });
  await openScreen(page, 'studio');
  await page.keyboard.press('Control+`');
  const term = page.getByTestId('v2-terminal');
  await expect(term.locator('.v2-term-line', { hasText: 'GPU ready' })).toBeVisible();
  await term.getByRole('searchbox', { name: 'Find in the log' }).fill('processing');
  await expect(term.locator('.v2-term-line')).toHaveCount(1);
  await term.getByRole('button', { name: 'copy' }).click();
  const copied = await page.evaluate(() => navigator.clipboard.readText());
  expect(copied).toContain('Processing <path>');
  expect(copied).not.toMatch(/ana|clips/);
});
