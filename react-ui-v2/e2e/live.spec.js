// React UI 2.0's actions against the REAL engine. Run with playwright.live.config.js only; read
// that file for what this needs and what it leaves behind.
//
// The mock cannot show these. Each one found a defect the mock suite passed:
// - a real swap preview (a "N swapped" frame, not just any status text);
// - In/Out: the frame on screen is the frame rendered. In 300 / Out 329 must render 30 frames that
//   start on source frame 300 (2617e3c; it used to render 29 from 301);
// - a finished render's /api/progress.output is an object, which blanked the app (d888e2d);
// - Pause, Resume and Stop as the engine reports them, and a stopped run kept out of History.
import { test as base, expect } from '@playwright/test';

const test = base.extend({
  api: async ({ page }, use) => {
    await use(async (path, body) => page.evaluate(async ([p, b]) => {
      const r = await fetch(p, b === undefined ? {} : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) });
      if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`);
      return r.json();
    }, [path, body]));
  },
});

test('Studio → preview, In/Out, Start/Pause/Resume/Stop, a full render, and the batch queue on the real engine', async ({ page, api }) => {
  const posts = [];
  const errors = [];
  page.on('request', (r) => { if (r.method() === 'POST') posts.push(new URL(r.url()).pathname); });
  page.on('pageerror', (e) => errors.push(e.message));
  await page.addInitScript(() => {
    try {
      sessionStorage.setItem('roop_v2_booted', '1');
      localStorage.setItem('roop_v2_fx', JSON.stringify({ ambient: false }));
    } catch { /* */ }
  });
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await page.getByTestId('studio').waitFor({ timeout: 30_000 });
  await page.waitForTimeout(3000);

  const [pre, preQueue, settings] = await Promise.all([api('/api/progress'), api('/api/queue'), api('/api/settings')]);
  const readyJob = (j) => ['QUEUED', 'RECOVERABLE', 'PREPARING', 'PROCESSING', 'PAUSE_REQUESTED', 'PAUSED']
    .includes(String(j.state || j.status).toUpperCase());
  test.skip(pre.processing || preQueue.running || preQueue.jobs.some(readyJob), 'the engine or queue already has work: nothing was changed');
  test.skip(settings.clear_output !== false || !settings.output_template?.includes('{time}'),
    'the test needs output clearing off and a time-stamped output template');
  const st = await api('/api/state');
  const t = st.targets?.[st.selected_target_index];
  test.skip(!t, 'no target is loaded in the engine');
  test.skip(t.frames < 31, 'the target needs at least 31 frames for a nontrivial In/Out range');
  const readiness = page.getByTestId('readiness');
  const why = (await readiness.count()) ? await readiness.innerText() : '';
  test.skip(!!why, `the studio is not ready to render: ${why}`);

  const mediaId = t.media_id || t.id;
  const orig = { start: t.start_frame, end: t.end_frame };
  const histBefore = (await api('/api/history')).entries[0]?.id;
  let startedAt;
  let queuedId;
  const waitUntilIdle = () => expect.poll(async () => (await api('/api/progress')).processing,
    { timeout: 120_000, intervals: [500] }).toBe(false);
  const startRun = async () => {
    const pending = page.waitForResponse((r) => r.request().method() === 'POST' && new URL(r.url()).pathname === '/api/swap');
    await page.getByTestId('run-start').click();
    const response = await pending;
    expect(response.ok(), 'the engine accepted this direct render').toBe(true);
    const run = await api('/api/progress');
    expect(run.processing, 'the test render is active').toBe(true);
    startedAt = run.started_at;
  };

  try {
    let faceAt = 0;
    await test.step('the preview swaps a real face', async () => {
      let status = '';
      for (const f of [2, 1, 300, 1200, 2500, 5000, 9000, 15000, 24000, 36000, 50000, 65000]) {
        if (f > t.frames) break;
        await page.locator('#tl-frame').fill(String(f));
        await page.locator('#tl-frame').press('Enter');
        for (let i = 0; i < 40; i++) {
          await page.waitForTimeout(500);
          status = await page.getByTestId('viewport-status').innerText().catch(() => '');
          if (/swapped|no face|refused|error/i.test(status)) break;
        }
        if (/\d+ swapped/.test(status)) { faceAt = f; break; }
      }
      expect(faceAt, `no frame swapped a face; last status: ${status}`).toBeGreaterThan(0);
    });

    const inAt = Math.min(faceAt, t.frames - 29);
    const setFrame = (f) => page.locator('#tl-frame').fill(String(f));
    const markOut = async (f) => {
      await setFrame(f);
      await page.getByRole('button', { name: /^Out$/ }).click();
      await expect.poll(async () => (await api('/api/state')).targets[st.selected_target_index].end_frame).toBe(f);
    };
    await test.step('In/Out through the timeline buttons: the frames on screen, 30 inclusive', async () => {
      await setFrame(inAt);
      await page.getByRole('button', { name: /^In$/ }).click();
      await expect.poll(async () => (await api('/api/state')).targets[st.selected_target_index].start_frame).toBe(inAt);
      await markOut(inAt + 29);
      const t2 = (await api('/api/state')).targets[st.selected_target_index];
      expect([t2.start_frame, t2.end_frame], 'the target list reports In/Out as set').toEqual([inAt, inAt + 29]);
      expect([t2.startframe, t2.endframe], 'the engine seeks to 0-based In-1 and ends after Out').toEqual([inAt - 1, inAt + 29]);
      await expect(page.locator('text=/in \\d+ · out \\d+/').first()).toContainText('30 f');
    });

    await test.step('Start → Pause → Resume → Stop, as the engine reports them', async () => {
      await markOut(Math.min(inAt + 119, t.frames));
      await startRun();
      const toolbar = page.getByTestId('run-controls-compact');
      await toolbar.getByTestId('run-pause').click({ timeout: 60_000 });
      await expect.poll(async () => (await api('/api/progress')).paused, { timeout: 90_000 }).toBe(true);
      await toolbar.getByTestId('run-resume').click();
      await expect.poll(async () => {
        const p = await api('/api/progress');
        return p.processing && !p.paused && !p.pause_requested;
      }).toBe(true);
      await expect(page.getByTestId('viewport-status')).toContainText('preview paused');
      const afterStop = [];
      page.on('response', (r) => {
        if (r.ok() && r.request().method() === 'POST' && new URL(r.url()).pathname === '/api/preview') afterStop.push(r);
      });
      await toolbar.getByTestId('run-stop').click();
      await waitUntilIdle();
      expect((await api('/api/progress')).desc).toBe('Stopped');
      await expect.poll(() => afterStop.length, { timeout: 120_000 }).toBeGreaterThan(0);
      expect(['/api/pause', '/api/resume', '/api/stop'].every((p) => posts.includes(p))).toBe(true);
      expect((await api('/api/history')).entries[0]?.id, 'a stopped run is not recorded').toBe(histBefore);
    });

    await test.step('a full In..Out render completes, writes 30 frames and lands in History', async () => {
      await markOut(inAt + 29);
      const topBefore = (await api('/api/history')).entries[0]?.id;
      await startRun();
      await waitUntilIdle();
      const done = await api('/api/progress');
      expect(done.error || '', `render ended: ${done.desc}`).toBe('');
      expect(done.desc).toBe('Done');
      const newest = (await api('/api/history')).entries[0];
      expect(newest?.id).not.toBe(topBefore);
      expect((newest.outputs || []).some((o) => /\.mp4$/i.test(o)), (newest.outputs || []).join(', ')).toBe(true);
      expect(newest.frames, 'In..Out inclusive: 30 frames, not 29').toBe(30);
      expect(newest.report?.stages?.STAGE_3_MAIN_SWAP?.faces_swapped,
        'a playable output is not enough: the engine must swap at least one face').toBeGreaterThan(0);
      // progress.output is now an object: the studio must still be there, naming it.
      await expect(page.getByTestId('run-deck')).toContainText('last output ·');
      await expect(page.getByTestId('screen-error')).toHaveCount(0);
    });

    await test.step('Batch → "Add current setup" queues a real job, and Remove takes it out', async () => {
      await page.evaluate(() => { window.location.hash = '#/batch'; });
      await page.getByTestId('batch').waitFor();
      await page.waitForTimeout(1500);
      const before = (await api('/api/queue')).jobs.map((j) => j.id);
      await page.getByTestId('batch-add-current').click();
      let added;
      await expect.poll(async () => {
        added = (await api('/api/queue')).jobs.find((j) => !before.includes(j.id) &&
          j.target_media_id === mediaId);
        return added?.id;
      }).toBeTruthy();
      queuedId = added.id;
      await page.getByTestId('queue-job').filter({ hasText: t.name }).and(page.locator('[data-state=QUEUED]'))
        .getByRole('button', { name: 'Remove' }).click();
      await expect.poll(async () => (await api('/api/queue')).jobs.map((j) => j.id)).toEqual(before);
      queuedId = undefined;
    });
  } finally {
    if (queuedId) await api('/api/queue/remove', { id: queuedId });
    const run = await api('/api/progress');
    if (run.processing && startedAt && run.started_at === startedAt) {
      await api('/api/stop', {});
      await waitUntilIdle();
    }
    // Never redraw the range while a different render owns the engine.
    if (!(await api('/api/progress')).processing) {
      await api('/api/target/set_frame', { which: 'start', frame: orig.start, target_media_id: mediaId });
      await api('/api/target/set_frame', { which: 'end', frame: orig.end, target_media_id: mediaId });
    }
  }
  const t3 = (await api('/api/state')).targets[st.selected_target_index];
  expect([t3.start_frame, t3.end_frame], 'In/Out restored').toEqual([orig.start, orig.end]);
  expect(errors).toEqual([]);
});
