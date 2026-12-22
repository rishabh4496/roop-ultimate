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

test('a render ending without an output label makes no success claim', async ({ page }) => {
  const running = { processing: true, paused: false, started_at: Date.now() / 1000,
    progress: 0.5, desc: 'Processing frame 20 / 100', output: null };
  let state = running;
  let socket;
  await page.route('**/api/progress', (route) => route.fulfill({ json: state }));
  await page.routeWebSocket('**/ws/telemetry', (ws) => {
    socket = ws;
    ws.send(JSON.stringify({ event: 'hello', ...running }));
  });
  await openScreen(page);
  await expect(page.getByTestId('run-controls-compact')).toHaveCount(1);

  state = { ...running, processing: false, progress: 1, desc: 'Done' };
  socket.send(JSON.stringify({ event: 'progress', ...state }));
  const toast = page.locator('.toast').filter({ hasText: 'No output label was available to the UI when processing ended' });
  await expect(toast).toBeVisible();
  await expect(page.locator('.toast')).not.toContainText(/Render finished|Your output is ready/);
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

test('Queue every target gives each target its own people → faceset mapping', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const { ids, media } = await page.evaluate(async () => {
    const st = await (await fetch('/api/state')).json();
    return { ids: (st.source_faces_info || []).map((f) => f.id), media: st.targets.map((t) => t.media_id || t.id) };
  });
  test.skip(ids.length < 2 || media.length < 2, 'needs two facesets and two targets in the mock');
  // The engine answers a select with THAT target's own context (api._target_context_payload). Here the
  // second target has two captured people, mapped crosswise to the first two facesets; the others have none.
  const context = (i) => ({
    target_media_id: media[i], selected_target_face_index: 0, selected_target_person_id: null, selected_reference_face_id: null,
    target_faces: [], target_names: [], target_faces_info: [], target_reference_face_ids: [],
    ...(i === 1
      ? { target_person_ids: ['p-a', 'p-b'], target_groups: [[0], [1]], target_person_source_mapping: { 'p-a': ids[1], 'p-b': ids[0] } }
      : { target_person_ids: [], target_groups: [], target_person_source_mapping: {} }),
  });
  await page.route((u) => u.pathname === '/api/target/select', async (route) => {
    const i = Number(JSON.parse(route.request().postData() || '{}').index);
    const json = await (await route.fetch()).json();
    await route.fulfill({ json: { ...json, ...context(i) } });
  });
  // The engine's /api/state carries the active target's context too; the mock's would undo the stub.
  await page.route((u) => u.pathname === '/api/state', async (route) => {
    const json = await (await route.fetch()).json();
    const i = Number(json.selected_target_index ?? 0);
    await route.fulfill({ json: i === 1 ? { ...json, ...context(i) } : json });
  });
  const start = await page.evaluate(async () => (await (await fetch('/api/state')).json()).selected_target_index);

  await openScreen(page, 'batch');
  await page.getByTestId('batch-add-every').click();
  await expect.poll(() => v2.posted('/api/queue/add_batch')).toBe(true);
  const jobs = v2.bodiesOf('/api/queue/add_batch')[0]?.jobs || [];
  expect(jobs.map((j) => j.target_media_id), 'one job per target, in bin order').toEqual(media);

  const mapped = jobs[1].payload;
  expect(mapped.face_mapping, 'person 1 → faceset 2, person 2 → faceset 1').toEqual([1, 0]);
  expect(mapped.source_mapping_ids).toEqual([ids[1], ids[0]]);
  expect(mapped.target_person_source_mapping).toEqual({ 'p-a': ids[1], 'p-b': ids[0] });

  // The starting target keeps the person readyStudio picked on it: its job is "Add current setup"'s.
  expect(jobs[0].payload.face_mapping.length, 'the open target keeps its own person').toBeGreaterThan(0);
  for (const job of jobs.slice(2)) {
    expect(job.payload.face_mapping, 'no captured people: the automatic job').toEqual([]);
    expect(['Selected face', 'Selected people']).not.toContain(job.payload.face_detection_mode);
  }

  const selects = v2.bodiesOf('/api/target/select');
  expect(selects.at(-1)?.index, 'the Studio ends on the target it started on').toBe(start);
  const automatic = jobs.length - 2;
  await expect(page.locator('.toast').filter({ hasText: `Queued ${jobs.length} targets (2 with their own cast${automatic ? `, ${automatic} automatic` : ''})` })).toBeVisible();
  // The engine hands a mapping back as faceset ids (the .fsz path), not cast positions: opened again,
  // the second target's people must still read as their facesets, not "By order".
  const names = await page.evaluate(async () => ((await (await fetch('/api/state')).json()).source_faces_info || []).map((f) => f.name));
  await openScreen(page, 'studio');
  await page.locator('[data-testid="targets"] .tile').nth(1).locator('button').first().click();
  const maps = page.locator('[data-testid="people"] select[id^="map-"]');
  await expect(maps).toHaveCount(2);
  await expect.poll(() => maps.evaluateAll((els) => els.map((s) => s.options[s.selectedIndex].text))).toEqual([names[1], names[0]]);
  expect(v2.errors).toEqual([]);
  await page.evaluate(() => fetch('/api/queue/clear', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' }));
});

test('a Selected people job shows the facesets it maps, not the one selected when it was queued', async ({ page, v2 }) => {
  await page.route((u) => u.pathname === '/api/queue', async (route) => {
    if (route.request().method() !== 'GET') return route.fallback();
    const json = await (await route.fetch()).json();
    const job = {
      id: 'mapjob000001', state: 'COMPLETED', target_name: 'two_people.mp4', source_name: 'carol.fsz', label: '',
      payload: { face_detection_mode: 'Selected people', source_mapping_names: ['alice.fsz', null, 'bob.fsz'] },
    };
    await route.fulfill({ json: { ...json, jobs: [job] } });
  });
  await openScreen(page, 'batch');
  const card = page.locator('[data-testid="batch"] li').filter({ hasText: 'two_people.mp4' });
  await expect(card).toContainText('alice.fsz + bob.fsz → two_people.mp4');
  await expect(card).not.toContainText('carol.fsz');
  await card.getByRole('button', { name: 'Job details' }).click();
  await expect(page.locator('dl').filter({ hasText: 'People' }).first()).toContainText('Person 1 → alice.fsz · Person 2 → untouched · Person 3 → bob.fsz');
  expect(v2.errors).toEqual([]);
});

test('an open tab follows the engine again after it restarts', async ({ page }) => {
  let status = { processing: false, desc: 'Before the restart', snapshot_seq: 5000, snapshot_epoch: 1000, log: ['before'] };
  await page.routeWebSocket('**/ws/telemetry', () => {});
  await page.route('**/api/progress', (route) => route.fulfill({ json: status }));
  await openScreen(page);
  await expect(page.getByTestId('run-controls-compact')).toHaveCount(0);
  // A new engine process counts from 1 again.
  let seq = 0;
  await page.unroute('**/api/progress');
  await page.route('**/api/progress', (route) => { seq += 1; return route.fulfill({ json: { processing: true, paused: false, started_at: Date.now() / 1000, desc: 'Processing frame 1 / 100', progress: 0.01, snapshot_seq: seq, snapshot_epoch: 2000, log: [] } }); });
  await expect(page.getByTestId('run-controls-compact')).toHaveCount(1, { timeout: 15_000 });
});
