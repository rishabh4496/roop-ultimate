// Start, Pause, Resume and Stop, and the path that queues a render in pieces.
import { test, expect, openScreen, readyStudio, stopEverything } from './fixtures.js';

test.afterEach(async ({ page }) => {
  await stopEverything(page);
  await page.request.post('/api/queue/clear', { data: {} });
});

test('Start renders; Pause, Resume and Stop reach the engine from the deck and the top bar', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const start = page.getByTestId('run-start');
  const readiness = page.getByTestId('readiness');
  const why = (await readiness.count()) ? await readiness.innerText() : '';
  expect(why, 'nothing is missing for a render').toBe('');
  await expect(start).toBeEnabled();
  await start.click();
  await expect.poll(() => v2.posted('/api/swap'), 'a plain render is one /api/swap').toBe(true);

  await expect(page.getByTestId('run-controls')).toHaveCount(1);
  await expect(page.getByTestId('run-controls-compact'), 'pause/stop on every screen').toHaveCount(1);

  await page.getByTestId('run-pause').first().click();
  await expect(page.getByTestId('run-resume').first()).toBeVisible();
  await page.getByTestId('run-resume').first().click();
  await expect(page.getByTestId('run-pause').first()).toBeVisible();
  await page.getByTestId('run-stop').first().click();
  await expect.poll(() => ['/api/pause', '/api/resume', '/api/stop'].every((p) => v2.posted(p))).toBe(true);
  await expect(page.getByTestId('run-start')).toBeVisible({ timeout: 15_000 });
  expect(v2.errors).toEqual([]);
});

test('Pause waits for the engine and accepts an already-finished render without claiming success', async ({ page, v2 }) => {
  const active = { processing: true, paused: false, pause_requested: false, started_at: Date.now() / 1000 };
  let state = active;
  let releasePause;
  const pending = new Promise((resolve) => { releasePause = resolve; });
  let firstPoll = true;
  await page.route('**/api/progress', async (route) => {
    if (firstPoll) firstPoll = false;
    else await pending;
    return route.fulfill({ json: state });
  });
  await page.routeWebSocket('**/ws/telemetry', (ws) => ws.send(JSON.stringify({ event: 'hello', ...state })));
  await page.route('**/api/pause', async (route) => {
    await pending;
    return route.fulfill({ json: { status: 'idle' } });
  });
  await openScreen(page);
  const controls = page.getByTestId('run-controls-compact');
  try {
    await controls.getByTestId('run-pause').click();
    await expect.poll(() => v2.posted('/api/pause')).toBe(true);
    await expect(controls.getByTestId('run-resume')).toHaveCount(0, { timeout: 1000 });
    await expect(controls.getByTestId('run-pause')).toBeDisabled();
  } finally {
    state = { ...active, processing: false, desc: 'Done' };
    releasePause();
  }
  await expect(controls).toHaveCount(0);
  await expect(page.locator('.toast').filter({ hasText: 'Pause requested' })).toHaveCount(0);
});

test('a range cut by a scene override is queued as pieces and the queue is started', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const total = await page.evaluate(async () => {
    const st = await (await fetch('/api/state')).json();
    return st.targets[st.selected_target_index]?.frames || 0;
  });
  test.skip(total < 120, `the mock target has ${total} frames`);
  const mark = async (frame, which) => {
    await page.locator('#tl-frame').fill(String(frame));
    await page.locator('#tl-frame').press('Enter');
    await page.getByRole('button', { name: new RegExp(`^${which}$`) }).click();
    await expect.poll(() => v2.bodiesOf('/api/target/set_frame').some((b) => b.which === (which === 'In' ? 'start' : 'end') && b.frame === frame)).toBe(true);
  };

  // An override covers the In–Out range it is added on: 50..80. Then the range goes back to the
  // whole clip, so the render is [1, 49] plain + [50, 80] overridden + [81, end] plain.
  await mark(50, 'In');
  await mark(80, 'Out');
  await page.getByTestId('tool-tab-scenes').click();
  await page.getByTestId('tool-scenes').getByRole('button', { name: /Override In/ }).click();
  await page.getByTestId('tool-scenes').getByRole('button', { name: /Mask feather/ }).first().click();
  await mark(1, 'In');
  await mark(total, 'Out');
  await expect(page.getByTestId('tools')).toContainText('renders in 3 pieces');

  await page.getByTestId('run-start').click();
  await expect.poll(() => v2.posted('/api/queue/add_batch')).toBe(true);
  await expect.poll(() => v2.posted('/api/queue/start')).toBe(true);
  expect(v2.posted('/api/swap'), 'pieces go through the queue, not one swap').toBe(false);
  const jobs = v2.bodiesOf('/api/queue/add_batch')[0]?.jobs || [];
  expect(jobs.map((j) => [j.frame_start, j.frame_end]), 'three pieces that tile the clip, 1-based inclusive').toEqual([[1, 49], [50, 80], [81, total]]);
  expect(new Set(jobs.map((j) => j.segment?.group)).size, 'one segment group').toBe(1);
  expect(v2.errors).toEqual([]);
});

test('Studio starts a waiting batch from its primary run button', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('run-queue').click();
  const start = page.getByTestId('run-start');
  await expect(start).toHaveText(/Start batch/);
  await start.click();
  await expect.poll(() => v2.posted('/api/queue/start')).toBe(true);
  expect(v2.posted('/api/swap')).toBe(false);
});

test('a delayed poll keeps the newest render phase from the socket', async ({ page }) => {
  const running = { processing: true, paused: false, started_at: Date.now() / 1000,
    progress: 0.2, desc: 'Processing frame 20 / 100', current_frame: 20, total_frames: 100 };
  let snapshot = running;
  let socket;
  let holdNext = false;
  let receivedPoll;
  let releasePoll;
  const pending = new Promise((resolve) => { receivedPoll = resolve; });
  const release = new Promise((resolve) => { releasePoll = resolve; });
  await page.route('**/api/progress', async (route) => {
    const data = snapshot;
    if (holdNext) {
      holdNext = false;
      receivedPoll();
      await release;
    }
    await route.fulfill({ json: data });
  });
  await page.routeWebSocket('**/ws/telemetry', (ws) => {
    socket = ws;
    ws.send(JSON.stringify({ event: 'hello', ...running }));
  });
  await openScreen(page);
  const bar = page.getByRole('progressbar', { name: 'Render progress' });
  await expect(bar).toHaveAttribute('aria-valuenow', '20');
  holdNext = true;
  await pending;
  snapshot = { ...running, progress: 1, desc: 'Combining video.' };
  socket.send(JSON.stringify({ event: 'progress', ...snapshot }));
  await expect(bar).toHaveAttribute('aria-valuetext', 'Finalizing');
  const oldPoll = page.waitForResponse((r) => new URL(r.url()).pathname === '/api/progress');
  releasePoll();
  await oldPoll;
  await page.evaluate(() => new Promise(requestAnimationFrame));
  await expect(bar).toHaveAttribute('aria-valuetext', 'Finalizing');
  await expect(bar).not.toHaveAttribute('aria-valuenow');
});
