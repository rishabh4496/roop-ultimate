// P5D: what the interface does while it moves, measures and deletes. The motion governor, the question before anything that
// cannot be undone, drags that are taken away, zones drawn on a reduced frame, and the stage panes.
import { test, expect, openScreen, readyStudio, answer } from './fixtures.js';

const html = (page) => page.evaluate(() => ({ motion: document.documentElement.dataset.motion, rendering: document.documentElement.classList.contains('is-rendering') }));

test.describe('motion governor', () => {
  test('a busy engine turns Signature down and says why; it comes back only after the engine stayed idle', async ({ page, v2 }) => {
    await page.emulateMedia({ reducedMotion: 'no-preference' });
    let socket;
    let revision = 1;
    const idle = { processing: false, engine_state: 'IDLE', engine_label: '', engine_model: '' };
    const say = (extra) => { revision += 1; socket.send(JSON.stringify({ event: 'progress', revision, ...idle, ...extra })); };
    await page.route('**/api/progress', (r) => r.fulfill({ json: { ...idle, revision } }));
    await page.routeWebSocket('**/ws/telemetry', (ws) => { socket = ws; ws.send(JSON.stringify({ event: 'hello', revision, ...idle })); });
    await openScreen(page);
    await expect.poll(() => html(page)).toEqual({ motion: 'signature', rendering: false });

    say({ engine_state: 'COMPILING_TRT', engine_label: 'Compiling TensorRT Engine...' });
    await expect.poll(() => html(page)).toEqual({ motion: 'quiet', rendering: true });
    await page.keyboard.press('Alt+s');
    await expect(page.getByTestId('motion-why')).toHaveText('Now Studio Quiet. The engine is preparing a model.');

    // Idle again: still quiet at first, then back to what was asked for, and the reason is gone.
    const since = Date.now();
    say({});
    await page.waitForTimeout(1200);
    expect(await html(page)).toEqual({ motion: 'quiet', rendering: true });
    await expect.poll(() => html(page), { timeout: 8000 }).toEqual({ motion: 'signature', rendering: false });
    expect(Date.now() - since).toBeGreaterThan(2800);
    await expect(page.getByTestId('motion-why')).toHaveCount(0);

    // The system setting is followed while the page is open, and it wins.
    await page.emulateMedia({ reducedMotion: 'reduce' });
    await expect.poll(() => html(page)).toEqual({ motion: 'instant', rendering: false });
    await expect(page.getByTestId('motion-why')).toContainText('reduced motion');
    expect(v2.errors).toEqual([]);
  });

  test('Quiet stops the decorative loops, Instant stops everything', async ({ page }) => {
    await page.emulateMedia({ reducedMotion: 'no-preference' });
    await openScreen(page);
    const loops = () => page.evaluate(() => document.getAnimations().filter((a) => a.effect?.getTiming().iterations === Infinity)
      .map((a) => a.effect.target.className?.baseVal ?? a.effect.target.className));
    await page.keyboard.press('Alt+s');
    await page.locator('#ws-drawer select').selectOption('quiet');
    await expect.poll(loops).toEqual([]);
    await page.locator('#ws-drawer select').selectOption('instant');
    await expect.poll(() => page.evaluate(() => document.getAnimations().length)).toBe(0);
  });
});

test.describe('the question before a delete', () => {
  const file = { name: 'take-1.mp4', url: '/outputs/take-1.mp4', size: 2048, mtime: 1_764_300_000 };
  const open = async (page, files) => {
    await page.route((u) => u.pathname === '/api/output', (r) => r.fulfill({ json: { files } }));
    await openScreen(page, 'outputs');
    await page.getByRole('checkbox', { name: /take-1/ }).first().click();
    const button = page.getByTestId('outputs-bulk-delete');
    await button.click();
    await expect(page.getByTestId('two-step')).toHaveAttribute('data-state', 'ARMED');
    return button;
  };

  test('it starts on Cancel; Escape, Cancel and leaving the screen do nothing and give the focus back', async ({ page, v2 }) => {
    const button = await open(page, [file]);
    await expect(page.getByTestId('two-step-cancel')).toBeFocused();
    await expect(page.getByTestId('two-step')).toContainText('cannot be undone');
    // Tab stays inside.
    await page.keyboard.press('Tab');
    await expect(page.getByTestId('two-step-go')).toBeFocused();
    await page.keyboard.press('Tab');
    await expect(page.getByTestId('two-step-cancel')).toBeFocused();
    await page.keyboard.press('Escape');
    await expect(page.getByTestId('two-step')).toHaveCount(0);
    await expect(button).toBeFocused();
    await button.click();
    await answer(page, false);
    await expect(button).toBeFocused();
    await button.click();
    await page.evaluate(() => { window.location.hash = '#/library'; });
    await expect(page.getByTestId('two-step')).toHaveCount(0);
    expect(v2.posted('/api/output/delete')).toBe(false);
  });

  test('a file rewritten while the question is open is not deleted', async ({ page, v2 }) => {
    const files = [{ ...file }];
    await open(page, files);
    files[0].mtime += 60; files[0].size = 4096;
    await page.getByTestId('outputs-refresh').evaluate((b) => b.click());
    await page.waitForTimeout(400);
    await page.getByTestId('two-step-go').click();
    await expect(page.getByTestId('two-step')).toContainText('changed while the question was open');
    await expect(page.getByTestId('two-step-go')).toBeDisabled();
    expect(v2.posted('/api/output/delete')).toBe(false);
  });

  test('while the engine works it can be put away, and a failure is still reported', async ({ page, v2 }) => {
    let release;
    const gate = new Promise((r) => { release = r; });
    await page.route((u) => u.pathname === '/api/output/delete', async (r) => { await gate; await r.fulfill({ status: 409, json: { message: 'the file is in use' } }); });
    await open(page, [{ ...file }]);
    await page.getByTestId('two-step-go').click();
    await page.getByRole('button', { name: 'Hide' }).click();
    await expect(page.getByTestId('two-step')).toHaveCount(0);
    release();
    await expect(page.getByText(/the file is in use/).first()).toBeVisible();
    expect(v2.bodiesOf('/api/output/delete')).toHaveLength(1);
  });

  test('two fast presses delete once, and it closes only when the engine answered', async ({ page, v2 }) => {
    const files = [{ ...file }];
    let release;
    const gate = new Promise((r) => { release = r; });
    await page.route((u) => u.pathname === '/api/output/delete', async (r) => { await gate; files.length = 0; await r.fulfill({ json: { ok: true } }); });
    await open(page, files);
    await page.getByTestId('two-step-go').dblclick();
    await expect(page.getByTestId('two-step')).toHaveAttribute('data-state', 'SUBMITTING');
    await page.waitForTimeout(300);
    await expect(page.getByTestId('two-step')).toHaveAttribute('data-state', 'SUBMITTING');
    release();
    await expect(page.getByTestId('two-step')).toHaveCount(0);
    expect(v2.bodiesOf('/api/output/delete')).toHaveLength(1);
  });

  test('a refused delete stays on screen with the engine\'s reason', async ({ page }) => {
    await page.route((u) => u.pathname === '/api/output/delete', (r) => r.fulfill({ status: 409, json: { message: 'the file is in use' } }));
    await open(page, [{ ...file }]);
    await page.getByTestId('two-step-go').click();
    await expect(page.getByTestId('two-step')).toHaveAttribute('data-state', 'ERROR');
    await expect(page.getByTestId('two-step')).toContainText('the file is in use');
    await expect(page.getByTestId('two-step-go')).toHaveCount(0);
    await page.getByTestId('two-step-cancel').click();
    await expect(page.getByTestId('two-step')).toHaveCount(0);
  });
});

test('Start says that it empties the output folder, and one press keeps the files', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.evaluate(() => fetch('/api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ clear_output: true }) }));
  try {
    await page.reload({ waitUntil: 'domcontentloaded' });
    const note = page.getByTestId('run-clears');
    await expect(note).toContainText('deletes your earlier renders', { timeout: 20_000 });
    await note.getByRole('button', { name: 'Keep my files' }).click();
    await expect(note).toHaveCount(0);
    await expect.poll(() => v2.bodiesOf('/api/settings').at(-1)).toMatchObject({ clear_output: false });
  } finally {
    await page.evaluate(() => fetch('/api/settings', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ clear_output: false }) }));
  }
});

test('a render whose engine stops answering says its numbers are old, and the interface stays quiet', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  const state = { processing: true, paused: false, started_at: Date.now() / 1000 - 60, progress: 0.3, desc: 'Processing frame 30 / 100', current_frame: 30, total_frames: 100, live_seq: 1 };
  let gone = false;
  await page.route('**/api/progress', (r) => (gone ? r.abort() : r.fulfill({ json: state })));
  await page.routeWebSocket('**/ws/telemetry', (ws) => ws.send(JSON.stringify({ event: 'hello', ...state })));
  await openScreen(page);
  const deck = page.getByTestId('run-deck');
  await expect(deck).toContainText('live');
  await expect(page.getByTestId('run-stale')).toHaveCount(0);
  gone = true;
  await expect(page.getByTestId('run-stale')).toContainText(/last heard at \d/, { timeout: 15_000 });
  await expect(deck).toContainText('no answer');
  expect(await html(page)).toEqual({ motion: 'quiet', rendering: true });
});

test('a zone drawn on a reduced 4K frame is saved in the pixels of the whole frame', async ({ page, v2 }) => {
  const wide = (json) => ({ ...json, targets: json.targets?.map((t) => ({ ...t, width: 3840, height: 2160 })) });
  await page.route((u) => ['/api/state', '/api/target/select'].includes(u.pathname), async (r) => { const res = await r.fetch(); await r.fulfill({ response: res, json: wide(await res.json()) }); });
  await page.route((u) => u.pathname === '/api/target/preview', (r) => r.fulfill({ contentType: 'image/svg+xml',
    body: '<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720"><rect width="1280" height="720" fill="#234"/></svg>' }));
  await readyStudio(page, v2);
  // Until a first preview arrives, the raw frame is what is on screen and what a zone is drawn on.
  await page.route((u) => u.pathname === '/api/preview', (r) => r.fulfill({ status: 503, json: { message: 'no preview now' } }));
  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(page.getByTestId('viewport')).toContainText('3840×2160');
  await page.getByTestId('tool-tab-roto').click();
  const box = await page.getByTestId('roto-layer').boundingBox();
  const at = (x, y) => page.mouse.click(box.x + box.width * x, box.y + box.height * y);
  await at(0.25, 0.25); await at(0.5, 0.25); await at(0.5, 0.5); await at(0.25, 0.25);
  await expect(page.getByTestId('tool-roto')).toContainText(/Exclude 1 · 3 pts/);
  await expect.poll(() => v2.bodiesOf('/api/preview').at(-1)?.roto_polygons?.length || 0, { timeout: 15_000 }).toBe(1);
  const zone = v2.bodiesOf('/api/preview').at(-1).roto_polygons[0];
  const points = (zone.points || zone.vertices).map((p) => (Array.isArray(p) ? p : [p.x, p.y]));
  [[960, 540], [1920, 540], [1920, 1080]].forEach(([x, y], i) => {
    expect(Math.abs(points[i][0] - x)).toBeLessThan(8);
    expect(Math.abs(points[i][1] - y)).toBeLessThan(8);
  });
});

test('Stages shows the original, the swap alone, the restored swap and the final preview, each as the engine stops there', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('mode-grid').click();
  const before = v2.bodiesOf('/api/preview').length;
  await page.getByTestId('pv-grid-kind-stages').click();
  const panes = page.getByTestId('pv-grid-pane');
  await expect(panes).toHaveCount(4);
  for (const [i, name] of ['Original', 'Swap only', 'Restored', 'Final preview'].entries()) await expect(panes.nth(i)).toContainText(name);
  await expect(page.locator('[data-testid="pv-grid"] img[data-pv-src="swap"]')).toHaveCount(4);
  const sent = v2.bodiesOf('/api/preview').slice(before).map((b) => [b.fake_preview, b.solo_stage || null]);
  for (const want of [[false, null], [true, 'swap'], [true, 'restore'], [true, null]]) expect(sent).toContainEqual(want);
  await expect(page.getByTestId('pv-grid-use')).toHaveCount(0);
  expect(v2.errors).toEqual([]);
});

test('the diagnostic layers say which preview they belong to and what the engine does not report', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('inspect-mask').click();
  const from = page.getByTestId('pv-diag-from');
  await expect(from).toContainText('preview, not a finished render');
  await expect(from).toContainText(/frame \d+/);
  await expect(from).toContainText('in frame pixels, 640×360');
  await expect(page.getByTestId('pv-diag-legend')).toContainText('not reported by the engine');
});

test('a timeline drag that the browser takes away changes nothing; a finished one is sent once', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const handle = page.locator('.tl-handle').last();
  const grab = async () => { const b = await handle.boundingBox(); await page.mouse.move(b.x + b.width / 2, b.y + b.height / 2); await page.mouse.down(); await page.mouse.move(b.x - 120, b.y + 4, { steps: 6 }); };
  const value = await handle.getAttribute('aria-valuenow');
  await grab();
  await expect(handle).not.toHaveAttribute('aria-valuenow', value);
  await page.evaluate(() => window.dispatchEvent(new PointerEvent('pointercancel', { pointerId: 1 })));
  await expect(handle).toHaveAttribute('aria-valuenow', value);
  await page.mouse.up();
  await page.waitForTimeout(200);
  expect(v2.bodiesOf('/api/target/set_frame')).toEqual([]);
  await grab();
  await page.mouse.up();
  await expect.poll(() => v2.bodiesOf('/api/target/set_frame').length).toBe(1);
  await page.evaluate((end) => fetch('/api/target/set_frame', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ which: 'end', frame: Number(end) }) }), value);
});
