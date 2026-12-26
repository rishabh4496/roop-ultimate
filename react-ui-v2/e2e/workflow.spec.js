// P5E: what can run, what is running, what needs a look, and what stopped - each told from the engine's own answers.
import { readFile } from 'node:fs/promises';
import AxeBuilder from '@axe-core/playwright';
import { test, expect, answer, openScreen, readyStudio, stopEverything, PNG_1X1 } from './fixtures.js';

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

  await page.getByRole('searchbox', { name: 'Find a model or file' }).fill('GPEN-BFR-512');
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

test('the review workbench goes through what was left open, keeps answers, and repairs one range only after a yes', async ({ page, v2 }) => {
  const review = {
    id: 'abcabcabcabc', created: Date.now() / 1000, revision: 1, generation: 1, first_frame: 1, frames: 200, fps: 30, parent: '', unrepairable: '', left_out: 0, size: [640, 360],
    target: { name: 'clip.mp4' }, output: { name: 'clip_out.mp4', exists: true }, open: 2,
    metrics: { items: 3, answered: 0, eligible: 200, accepted: 0, coverage: 0, left_alone_eligible: 12, abstention_eligible: 0.06, ineligible: 0, abstention_ineligible: null, false_additions: 0, unknown_frames: 0 },
    events: [
      { seq: 1, kind: 'review', frame: 61, last_frame: 70, track: '1', reason: 'target_ambiguity', detail: 'over match threshold', seconds: 2, answer: '', answers: ['approved_selection', 'abstain'] },
      { seq: 2, kind: 'review', frame: 101, last_frame: 102, track: '1', reason: 'protected_occlusion', detail: 'occluded', seconds: 3.3, answer: '', answers: ['approved_selection', 'abstain'] },
      { seq: 3, kind: 'qc', frame: 71, last_frame: 100, track: '1', reason: 'candidate_reference_diff', detail: 'swapped with source 1', seconds: 2.3, answer: '', answers: ['approved_selection', 'original'] },
    ],
  };
  const sent = { frames: new Set(), repair: [], resolve: [] };
  await page.route((u) => u.pathname.startsWith('/api/reviews'), async (r) => {
    const url = new URL(r.request().url());
    const body = r.request().method() === 'POST' ? r.request().postDataJSON() : null;
    if (url.pathname === '/api/reviews') return r.fulfill({ json: url.searchParams.get('id') ? review : { reviews: [{ ...review, events: undefined }], keep: 50 } });
    if (url.pathname.endsWith('/frame')) { sent.frames.add(`${url.searchParams.get('view')}:${url.searchParams.get('frame')}`); return r.fulfill({ contentType: 'image/png', body: PNG_1X1 }); }
    if (url.pathname.endsWith('/faces')) return r.fulfill({ json: { faces: [{ track: 1, status: 'NO_TARGET', x0: 10, y0: 10, x1: 90, y1: 90, protected: 0 }] } });
    if (url.pathname.endsWith('/resolve')) {
      sent.resolve.push(body);
      review.revision += 1;
      review.events.find((e) => e.seq === body.seqs[0]).answer = body.resolution === 'reopened' ? '' : body.resolution;
      review.metrics.answered = review.events.filter((e) => e.answer).length;
      return r.fulfill({ json: review });
    }
    if (url.pathname.endsWith('/plan')) return r.fulfill({ json: { mode: 'original', owned: [51, 100], render: [51, 100], whole: false, changed_settings: [] } });
    if (url.pathname.endsWith('/repair')) { sent.repair.push(body); return r.fulfill({ json: { job: 'j', started: true } }); }
    return r.fulfill({ status: 404, json: { message: 'not in this test' } });
  });
  const state = { processing: false, paused: false, progress: 0, desc: '', live_seq: 1 };
  await page.route('**/api/progress', (r) => r.fulfill({ json: state }));
  await page.routeWebSocket('**/ws/telemetry', () => {});
  await openScreen(page, 'outputs');
  await page.getByRole('button', { name: 'Go through clip_out.mp4' }).click();
  const bench = page.getByTestId('review-bench');
  await expect(bench.getByTestId('review-item')).toContainText('Not sure this is the person you chose, face track 1, frames 61–70');
  await expect(bench.getByTestId('review-stage').getByRole('img')).toHaveCount(2);
  await expect(bench.getByTestId('review-faces')).toContainText('Face track 1: not chosen, left alone');

  await page.keyboard.press('ArrowRight');
  await expect(bench.getByTestId('review-frame')).toContainText('frame 62');
  await page.keyboard.press('ArrowDown');
  await expect(bench.getByTestId('review-frame')).toContainText('frame 101');
  await page.keyboard.press('ArrowUp');
  await page.keyboard.press('2');                 // right to leave alone, and on to the next open one
  await expect(bench.getByTestId('review-item')).toContainText('Something covered the face');
  Object.assign(state, { processing: true, started_at: Date.now() / 1000, progress: 0.1, desc: 'Processing frame 10 / 100' });
  await expect(page.locator('html')).toHaveClass(/is-rendering/, { timeout: 15_000 });
  await expect(bench.getByTestId('review-frame')).toContainText('frame 101');       // a render that starts does not lose the place
  await page.setViewportSize({ width: 360, height: 800 });
  expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), 'a phone during a render').toBeLessThanOrEqual(0);
  await page.setViewportSize({ width: 1280, height: 800 });
  Object.assign(state, { processing: false, progress: 1, desc: 'Done' });
  await expect(bench.getByTestId('review-summary')).toContainText('1 of 3 looked at');
  expect(sent.resolve[0]).toMatchObject({ revision: 1, seqs: [1], resolution: 'abstain' });

  await bench.getByRole('button', { name: 'Loop' }).click();
  await expect.poll(() => sent.frames.has('output:106')).toBe(true);
  await bench.getByRole('button', { name: 'Loop' }).click();
  await bench.getByRole('button', { name: 'Changes' }).click();
  await expect(bench.getByRole('img', { name: /Changed pixels/ })).toBeVisible();

  await bench.getByRole('button', { name: /^Swapped/ }).click();
  await expect(bench.getByTestId('review-repair')).toHaveCount(0);        // nothing to do before a decision
  await bench.getByRole('button', { name: /Should not be swapped/ }).click();
  await bench.getByTestId('review-repair').click();
  const ask = page.getByTestId('two-step');
  await expect(ask).toContainText('Frames 51–100 are encoded once more');
  await page.getByTestId('two-step-cancel').click();
  expect(sent.repair).toEqual([]);
  await bench.getByTestId('review-repair').click();
  await page.getByTestId('two-step-go').click();
  await expect.poll(() => sent.repair.length).toBe(1);
  expect(sent.repair[0]).toMatchObject({ id: review.id, revision: 3, seq: 3 });
  expect(sent.repair[0].consent_attested).toBeUndefined();
  await expect(page.getByTestId('two-step')).toHaveCount(0);
  expect((await new AxeBuilder({ page }).include('[data-testid="review-bench"]').analyze()).violations.map((v) => `${v.id}: ${v.nodes[0].html}`)).toEqual([]);
  for (const width of [360, 768, 1600]) {
    await page.setViewportSize({ width, height: 800 });
    expect(await bench.evaluate((el) => el.scrollWidth - el.clientWidth), `${width} px wide`).toBeLessThanOrEqual(0);
    const go = await page.getByRole('button', { name: 'Go through clip_out.mp4' }).boundingBox();
    expect(go.x + go.width, `the button at ${width} px`).toBeLessThanOrEqual(width);
    expect(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth), `page at ${width} px`).toBeLessThanOrEqual(0);
  }
  await bench.screenshot({ path: test.info().outputPath('bench.png') });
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
  await expect(check).toContainText('180 frames · 6.00 s of sound');
  await expect(check).toContainText('same as the source');
  await expect(check).toContainText("only the first of the source's 2 audio tracks");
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

test('the permission question is the app\'s own: Cancel sends nothing, and only Authorize starts a preview', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.evaluate(() => { window.__askByHand = true; });
  await page.getByTestId('mode-original').click(); // drops the permission given so far
  await expect.poll(() => v2.posted('/api/preview/consent/revoke')).toBe(true);
  const swapped = () => v2.bodiesOf('/api/preview').filter((b) => b?.preview_consent_id).length;
  const before = swapped();
  const swap = page.getByTestId('mode-swap');
  await swap.click();
  await answer(page, false, 'informed consent');
  await expect(page.getByTestId('viewport')).toContainText('Preview not authorized');
  expect(swapped()).toBe(before);
  await page.getByTestId('pv-retry').click();
  await answer(page, true, 'cannot verify real-world permission');
  await expect.poll(swapped).toBeGreaterThan(before);

  const start = page.getByRole('button', { name: 'Start render' }).first();
  await start.click();
  await answer(page, false, 'Authorize rendering this target?');
  expect(v2.posted('/api/swap')).toBe(false);
  await start.click();
  await answer(page, true);
  await expect.poll(() => v2.bodiesOf('/api/swap').map((b) => b.consent_attested)).toEqual([true]);
  await stopEverything(page);
  expect(v2.errors).toEqual([]);
});

test('one Authorize covers the preview and the render of the same clip, person and source, also after a reload', async ({ page, v2 }) => {
  // The mock's people have no lasting id; the engine's do.
  await page.route('**/api/state', async (route) => {
    const json = await (await route.fetch()).json();
    if (json.target_faces?.length) Object.assign(json, { target_person_ids: json.target_faces.map((_, i) => `tp_${i}`), selected_target_person_id: 'tp_0' });
    await route.fulfill({ json });
  });
  await readyStudio(page, v2);
  await page.reload(); // reads the ids; the fixture answers the question
  const saved = () => page.evaluate(() => JSON.parse(localStorage.getItem('roop.v2.authorized') || '[]').length);
  await expect.poll(saved).toBe(1);
  await page.addInitScript(() => { window.__askByHand = true; });
  await page.reload();
  await page.getByRole('button', { name: 'Start render' }).first().click();
  await expect.poll(() => v2.bodiesOf('/api/swap').map((b) => b.consent_attested)).toEqual([true]);
  await expect(page.getByTestId('two-step')).toHaveCount(0);
  await stopEverything(page);
  expect(v2.errors).toEqual([]);
});

test('history: a run is deleted only after the question is answered', async ({ page, v2 }) => {
  await openScreen(page, 'history');
  const rows = page.getByRole('button', { name: 'Delete from history' });
  await expect(rows.first()).toBeVisible();
  const before = await rows.count();
  await rows.first().click();
  await answer(page, false, 'The output file stays');
  expect(v2.posted('/api/history/delete')).toBe(false);
  await rows.first().click();
  await answer(page, true);
  await expect(rows).toHaveCount(before - 1);
  expect(v2.errors).toEqual([]);
});

test('every screen has one main heading, and folding a panel shows where the keyboard is', async ({ page }) => {
  for (const id of ['studio', 'batch', 'library', 'faces', 'models', 'editor', 'outputs', 'history', 'settings', 'live', 'model-center']) {
    await page.goto(`#/${id}`);
    await expect(page.locator('h1'), id).toHaveCount(1);
  }
  await page.goto('#/studio');
  const fold = page.locator('.lay-fold').first();
  await page.locator('.lay-gutter').first().focus();
  await page.keyboard.press('Tab');
  await expect(fold).toBeFocused();
  await expect(fold).not.toHaveCSS('outline-style', 'none');
});

test('settings saved in one tab reach the other when it is used again', async ({ page, context }) => {
  await openScreen(page, 'studio');
  const value = (p) => p.evaluate(() => fetch('/api/settings').then((r) => r.json()).then((s) => s.max_threads));
  const was = await value(page);
  await openScreen(page, 'settings');
  const other = await context.newPage();
  await other.goto(page.url());
  await other.evaluate((n) => fetch('/api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ max_threads: n }) }), was + 5);
  await page.getByTestId('settings-search').fill('max_threads');
  const field = page.locator('[data-sb-row] input').first();
  await expect(field).toHaveValue(String(was));
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await expect(field).toHaveValue(String(was + 5));
  await page.evaluate((n) => fetch('/api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ max_threads: n }) }), was);
  await other.close();
});

// Every answer late, then every answer empty or of the wrong shape: the screen must still open and say something.
for (const [name, wrong] of [['late', null], ['{}', '{}'], ['null', 'null'], ['[]', '[]']]) {
  test(`P5E lists answering ${name} do not break a screen`, async ({ page }) => {
    const crashes = [];
    page.on('pageerror', (e) => crashes.push(e.message));
    if (wrong === null) await page.route((u) => u.pathname.startsWith('/api/'), async (r) => { await new Promise((ok) => { setTimeout(ok, 1500); }); await r.fallback(); });
    else await page.route((u) => ['/api/models/engines', '/api/quality/exceptions', '/api/history', '/api/projects', '/api/provenance/receipt'].includes(u.pathname), (r) => r.fulfill({ contentType: 'application/json', body: wrong }));
    for (const [id, root] of [['model-center', 'models'], ['models', 'models'], ['outputs', 'outputs'], ['history', 'history']]) {
      await page.goto(`#/${id}`);
      await expect(page.getByTestId(root), `${id} opens`).toBeVisible({ timeout: 15_000 });
      await expect(page.locator('main')).not.toContainText(/something went wrong|crashed/i);
    }
    expect(crashes).toEqual([]);
  });
}
