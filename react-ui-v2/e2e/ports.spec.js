// The last React UI 1.0 features ported to 2.0: render monitors, scopes, the timeline's audio rows, the
// clip frame of video-to-faceset, Face Bank, the identity keyframe editor and 1.0's quality profiles.
// Each asserts what reaches the engine (or what the engine's answer draws), not only that a panel renders.
import { test, expect, openScreen, readyStudio, stopEverything, PNG_1X1 } from './fixtures.js';

test.afterEach(async ({ page }) => { await stopEverything(page); });

const running = (extra = {}) => ({
  processing: true, paused: false, started_at: Date.now() / 1000, progress: 0.3,
  desc: 'Processing frame 30 / 100', current_frame: 30, total_frames: 100, live_seq: 7, ...extra,
});

test('render monitors: live frame keyed on live_seq, head pose, per-frame timing + report, ROOP_PROFILE stages, GPU load', async ({ page, v2 }) => {
  let state = running();
  let socket;
  const seqs = [];
  let profile = { enabled: false, stages: [] };
  await page.route('**/api/progress', (route) => route.fulfill({ json: state }));
  await page.route('**/api/live_frame**', (route) => {
    seqs.push(Number(new URL(route.request().url()).searchParams.get('seq')));
    return route.fulfill({ status: 200, contentType: 'image/png', body: PNG_1X1 });
  });
  await page.route('**/api/system/profile', (route) => route.fulfill({ json: profile }));
  await page.route('**/api/system/telemetry', (route) => route.fulfill({ json: { gpu_util: 41, cpu_percent: 22, vram_used: 5.1, vram_total: 12, ram_used: 20, ram_total: 64 } }));
  await page.routeWebSocket('**/ws/telemetry', (ws) => { socket = ws; ws.send(JSON.stringify({ event: 'hello', ...state })); });
  await openScreen(page);

  const monitor = page.getByTestId('run-monitor');
  await expect(monitor).toBeVisible();
  // Live frame: fetched with the engine's sequence number, refetched when it moves.
  await expect(page.getByTestId('run-peek-img')).toBeVisible();
  expect(seqs).toContain(7);
  state = running({ live_seq: 9 });
  socket.send(JSON.stringify({ event: 'progress', ...state }));
  await expect.poll(() => seqs.includes(9), { timeout: 8_000 }).toBe(true);
  await expect(page.getByTestId('run-peek')).toContainText('frame #9');

  // Head pose: the mock's trajectory has two tracks.
  await page.getByTestId('run-mon-pose').click();
  await expect(page.getByTestId('head-pose-face')).toHaveCount(2);
  await expect(page.getByTestId('head-pose-hud')).toHaveAttribute('data-status', 'live');

  // Tracking: which tracker ran, the hard spans and the lock.
  await page.getByTestId('run-mon-tracking').click();
  await expect(page.getByTestId('run-tracking')).toContainText('samurai_sentry_tapnext · adaptive_fast');
  await expect(page.getByTestId('run-tracking')).toContainText('3 (36 faces placed by points)');
  await expect(page.getByTestId('run-tracking')).toContainText('on: 300 of 300 faces');

  // Per-frame timing: nothing invented before the engine sends a split; then the table and the report.
  await page.getByTestId('run-mon-timing').click();
  await expect(page.getByTestId('run-timing-empty')).toBeVisible();
  for (const swap of [12, 14, 13]) {
    socket.send(JSON.stringify({ event: 'progress', ...state, dashboard: { active: true, stages: {}, telemetry: { latency_ms: { decode: 2, swap, mask: 4, restore: 9 } } } }));
    await page.waitForTimeout(700);
  }
  const timing = page.getByTestId('run-timing');
  await expect(timing).toContainText('Swap');
  await expect(timing).not.toContainText('Encode');   // never reported, so never shown
  await expect(timing.locator('tr', { hasText: 'Swap' })).toContainText('14.0');   // the max of the windows
  const download = page.waitForEvent('download');
  await page.getByTestId('run-timing-export').click();
  const report = JSON.parse(await (await (await download).createReadStream()).toArray().then((c) => Buffer.concat(c).toString('utf8')));
  expect(report.kind).toBe('render-timing');
  expect(report.stage_ms.swap.max).toBe(14);
  expect(report.windows.length).toBe(3);
  expect(typeof report.settings).toBe('object');

  // Stages: off says how to turn it on; on draws the engine's rows.
  await page.getByTestId('run-mon-profile').click();
  await expect(page.getByTestId('run-profile-off')).toContainText('ROOP_PROFILE=1');
  profile = { enabled: true, stages: [{ stage: 'swap', total_s: 12.5, share: 0.5, calls: 1000, ms_per_call: 12.5 }, { stage: 'enhance', total_s: 10, share: 0.4, calls: 1000, ms_per_call: 10 }] };
  await expect(page.getByTestId('run-profile')).toContainText('enhance', { timeout: 8_000 });

  // GPU busy line from /api/system/telemetry.
  await expect(page.getByTestId('run-load')).toContainText('GPU busy 41%');
  expect(v2.errors).toEqual([]);
});

test('scopes: parade, waveform and vectorscope of the swap or the original frame, from the viewport menu', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByRole('button', { name: 'Guides and view options' }).click();
  await page.getByTestId('pv-scopes-row').click();
  await page.keyboard.press('Escape');
  const scopes = page.getByTestId('pv-scopes-panel');
  await expect(scopes).toBeVisible();
  await expect(page.getByTestId('pv-scope-stats')).toContainText(/luma \d+–\d+%/, { timeout: 10_000 });
  await page.getByTestId('pv-scope-vector').click();
  await expect(scopes).toHaveAttribute('data-kind', 'vector');
  await expect(page.getByTestId('pv-scope-stats')).toContainText(/on skin line (—|\d+%)/);
  await page.getByTestId('pv-scope-orig').click();
  await expect(scopes).toHaveAttribute('data-side', 'orig');
  await page.getByTestId('pv-scope-luma').click();
  await expect(page.getByTestId('pv-scope-stats')).toContainText(/luma \d+–\d+%/, { timeout: 10_000 });
  // The choice persists with the other viewport preferences.
  await page.reload();
  await expect(page.getByTestId('pv-scopes-panel')).toHaveAttribute('data-kind', 'luma', { timeout: 20_000 });
  await page.getByRole('button', { name: 'Close scopes' }).click();
  await expect(page.getByTestId('pv-scopes-panel')).toHaveCount(0);
  expect(v2.errors).toEqual([]);
});

test('timeline: the clip\'s audio waveform row reads /api/target/waveform', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const lane = page.getByTestId('audio-lane-clip');
  await expect(lane).toHaveAttribute('data-status', 'ready', { timeout: 10_000 });
  await expect(lane.locator('canvas')).toHaveAttribute('aria-label', /Clip audio waveform, \d+\.\d s/);
  expect(v2.errors).toEqual([]);
});

test('people: Face Bank scans and clusters the clip with apply:true', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('people-facebank').click();
  await page.getByTestId('two-step-go').click();
  await expect.poll(() => v2.bodiesOf('/api/target/face_bank').length).toBe(1);
  const body = v2.bodiesOf('/api/target/face_bank')[0];
  expect(body.apply).toBe(true);
  expect(body.clustering_method).toBe('dbscan');
  expect(typeof body.target_media_id).toBe('string');
  expect(v2.errors).toEqual([]);
});

test('blend keyframes: shares, a bezier easing and the engine\'s track readout', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  if ((await page.locator('[data-cast-tile]').count()) < 2) {
    await page.getByTestId('cast-add-input').setInputFiles({ name: 'bo.png', mimeType: 'image/png', buffer: PNG_1X1 });
    await expect.poll(() => page.locator('[data-cast-tile]').count()).toBeGreaterThanOrEqual(2);
  }
  await page.getByTestId('tool-tab-blend').click();
  const tab = page.getByTestId('tool-blend');
  const ids = tab.locator('button[aria-pressed]');
  for (let i = 0; i < 2; i++) if ((await ids.nth(i).getAttribute('aria-pressed')) !== 'true') await ids.nth(i).click();
  if ((await tab.getByTestId('kf-row').count()) === 0) await tab.getByRole('button', { name: /Key at/ }).click();
  await expect(tab.getByTestId('kf-row')).toHaveCount(1);

  // The engine's reading of the track appears under the list.
  await expect(tab.getByTestId('kf-readout')).toBeVisible({ timeout: 8_000 });
  expect(v2.posted('/api/identity/keyframes/evaluate')).toBe(true);

  // Open the keyframe: shares per source, and a bezier box once the curve is Bezier.
  await tab.getByTestId('kf-open').click();
  const editor = tab.getByTestId('kf-editor');
  await expect(editor.getByTestId(/kf-share-/)).toHaveCount(2);
  await editor.getByRole('slider', { name: /Share of/ }).first().fill('80');
  await tab.getByLabel('Curve').selectOption('cubic_bezier');
  await expect(editor.getByTestId('kf-bezier')).toBeVisible();
  const handle = editor.getByTestId('kf-bezier-handle-1');
  await handle.focus();
  await page.keyboard.press('ArrowUp');
  await expect.poll(() => {
    const last = v2.bodiesOf('/api/identity/keyframes/evaluate').at(-1);
    const k = last?.recipe?.keyframes?.[0];
    return k ? { curve: k.curve, y1: Number(k.bezier?.[1]?.toFixed(2)), has80: Object.values(k.weights || {}).includes(80) } : null;
  }, { timeout: 8_000 }).toEqual({ curve: 'cubic_bezier', y1: 0.02, has80: true });

  // The mock keeps the blend between tests (tools.spec adds the first keyframe): leave none behind.
  const remove = tab.getByRole('button', { name: 'Remove keyframe' });
  while (await remove.count()) await remove.first().click();
  await expect(tab).toContainText(/Keyframes · 0/);
  await expect.poll(() => v2.bodiesOf('/api/identity/blend').at(-1)?.keyframes?.length ?? v2.bodiesOf('/api/identity/blend').at(-1)?.recipe?.keyframes?.length).toBe(0);
  expect(v2.errors).toEqual([]);
});

test('video to faceset: the frame under the slider is shown (Editor and Face Manager)', async ({ page, v2 }) => {
  await openScreen(page, 'editor');
  const panel = page.getByTestId('editor-faceset');
  await panel.locator('input[type=file]').setInputFiles({ name: 'clip.mp4', mimeType: 'video/mp4', buffer: Buffer.from('not really a video') });
  const img = panel.getByTestId('clip-frame').locator('img');
  await expect(img).toHaveAttribute('src', /\/api\/facemgr\/frame\?frame=1&/);
  await panel.getByRole('slider', { name: 'Frame' }).fill('40');
  await expect(img).toHaveAttribute('src', /frame=40&/);
  await expect.poll(() => img.evaluate((el) => el.naturalWidth)).toBeGreaterThan(0);

  await openScreen(page, 'faces');
  await page.locator('input[type=file][accept="image/*,video/*"]').setInputFiles({ name: 'clip2.mp4', mimeType: 'video/mp4', buffer: Buffer.from('x') });
  await expect(page.getByTestId('clip-frame').locator('img')).toHaveAttribute('src', /frame=1&/);
  expect(v2.errors).toEqual([]);
});

test('quality presets carry 1.0\'s Cinematic, Group scenes and Low VRAM profiles, fitted to the engine', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('presets-toggle').click();
  for (const id of ['cinematic', 'group', 'lowvram']) await expect(page.getByTestId(`preset-builtin-${id}`)).toBeVisible();
  await page.getByTestId('preset-builtin-group').click();
  await expect(page.getByTestId('preset-diff')).toBeVisible();
  await page.getByTestId('preset-diff-apply').click();
  await expect.poll(() => v2.bodiesOf('/api/settings').some((b) => b.selected_enhancer === 'Codeformer' && b.track_identities === true && b.max_face_distance === 0.75)).toBe(true);
  expect(v2.errors).toEqual([]);
});
