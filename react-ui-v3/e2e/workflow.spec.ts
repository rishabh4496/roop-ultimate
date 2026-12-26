// Core workstation workflow E2E specs for React UI 3.0.
// Selects elements by role/accessible name and contract host data-testids only.
import { expect, PNG_1X1, test } from './fixtures';
import { HOST_TEST_IDS, NAMES } from './names';

test('cold start: add source, add target, pick face, preview consent, scrub, set in/out, start/pause/resume/stop', async ({ page, v3 }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await expect(page.getByTestId(HOST_TEST_IDS.viewport)).toBeVisible();

  // Add source image
  const sourceInput = page.getByLabel(NAMES.addSourceInputLabel);
  await sourceInput.setInputFiles({ name: 'source.png', mimeType: 'image/png', buffer: PNG_1X1 });
  await expect.poll(() => v3.posted('/api/source/add')).toBe(true);

  // Add / select target clip
  const targetBtn = page.getByRole('button', { name: NAMES.addTargetButton }).first();
  await targetBtn.click();

  // Pick a detected face
  const pickBtn = page.getByRole('button', { name: NAMES.pickFaceButton }).first();
  await pickBtn.click();
  await expect.poll(() => v3.posted('/api/target/use_face')).toBe(true);

  // Preview consent dialog (authorize if prompted)
  const consentDialog = page.getByRole('dialog', { name: NAMES.twoStepDialog });
  if (await consentDialog.isVisible().catch(() => false)) {
    await consentDialog.getByRole('button', { name: NAMES.twoStepConfirmButton }).click();
    await expect.poll(() => v3.posted('/api/preview/authorize')).toBe(true);
  }

  // Scrub timeline via guaranteed role="slider" named "Timeline"
  const timeline = page.getByRole('slider', { name: NAMES.timelineSlider });
  await expect(timeline).toBeVisible();
  const beforeFrame = Number(await timeline.getAttribute('aria-valuenow'));
  await timeline.focus();
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('ArrowRight');
  await expect.poll(async () => Number(await timeline.getAttribute('aria-valuenow'))).toBeGreaterThan(beforeFrame);

  // Set in/out points
  const inSlider = page.getByRole('slider', { name: NAMES.inPointSlider });
  const outSlider = page.getByRole('slider', { name: NAMES.outPointSlider });
  await inSlider.focus();
  await page.keyboard.press('ArrowRight');
  await outSlider.focus();
  await page.keyboard.press('ArrowLeft');
  await expect.poll(() => v3.posted('/api/target/set_frame')).toBe(true);

  // Render lifecycle: start -> pause -> resume -> stop
  await page.getByRole('button', { name: NAMES.startRenderButton }).click();
  await expect.poll(() => v3.posted('/api/swap')).toBe(true);
  await page.getByRole('button', { name: NAMES.pauseRenderButton }).click();
  await expect.poll(() => v3.posted('/api/pause')).toBe(true);
  await page.getByRole('button', { name: NAMES.resumeRenderButton }).click();
  await expect.poll(() => v3.posted('/api/resume')).toBe(true);
  await page.getByRole('button', { name: NAMES.stopRenderButton }).click();
  await expect.poll(() => v3.posted('/api/stop')).toBe(true);
});

test('roto canvas: add, drag, and keyboard-nudge a vertex', async ({ page }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: NAMES.rotoToolButton }).click();
  const roto = page.getByTestId(HOST_TEST_IDS.roto);
  await expect(roto).toBeVisible();
  const box = await roto.boundingBox();
  if (!box) throw new Error('RotoCanvas has no bounding box');

  const before = await roto.screenshot({ animations: 'disabled' });
  // Add a vertex
  await page.mouse.click(box.x + box.width * 0.4, box.y + box.height * 0.4);
  // Drag the vertex
  await page.mouse.move(box.x + box.width * 0.4, box.y + box.height * 0.4);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.55, box.y + box.height * 0.5, { steps: 10 });
  await page.mouse.up();
  // Keyboard nudge
  await roto.focus();
  await page.keyboard.press('ArrowRight');
  await page.keyboard.press('ArrowDown');
  const after = await roto.screenshot({ animations: 'disabled' });
  expect(before.equals(after)).toBe(false);
});

test('3D inspector opens on demand', async ({ page }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: NAMES.open3dInspectorButton }).click();
  await expect(page.getByTestId(HOST_TEST_IDS.meshInspector)).toBeVisible();
});

test('upscale grid and parameter sweep trigger engine requests', async ({ page, v3 }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: NAMES.gridModeButton }).click();
  await page.getByRole('button', { name: NAMES.upscaleGridButton }).click();
  await expect.poll(() => v3.posted('/api/preview_upscale')).toBe(true);
  await page.getByRole('button', { name: NAMES.sweepGridButton }).click();
  await expect.poll(() => v3.posted('/api/preview/sweep')).toBe(true);
});

test('telemetry HUD receives live WebSocket samples', async ({ page }) => {
  const socket: { send: ((msg: unknown) => void) | null } = { send: null };
  await page.routeWebSocket(/\/ws\/telemetry/, (ws) => {
    socket.send = (msg) => {
      try {
        ws.send(JSON.stringify(msg));
      } catch {
        // Closed during teardown.
      }
    };
    socket.send({ event: 'hello', processing: false, fps: 0 });
  });

  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  const hud = page.getByTestId(HOST_TEST_IDS.telemetryHud);
  await expect(hud).toBeVisible();
  const before = await hud.screenshot({ animations: 'disabled' });

  for (let i = 1; i <= 15; i += 1) {
    if (socket.send) {
      socket.send({
        event: 'progress',
        processing: true,
        fps: 10 + i * 1.5,
        faces_per_sec: 15 + i,
        gpu_util: 40 + (i % 50),
        vram_used_mb: 4000 + i * 100,
        vram_total_mb: 12288,
        cpu_util: 30 + i,
        ram_used_mb: 9000 + i * 50,
        ram_total_mb: 32768,
      });
    }
    await page.waitForTimeout(30);
  }
  await page.waitForTimeout(200);
  const after = await hud.screenshot({ animations: 'disabled' });
  expect(before.equals(after)).toBe(false);
});

test('command palette opens and closes with Escape', async ({ page }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: NAMES.commandPaletteButton }).click();
  const dialog = page.getByRole('dialog', { name: NAMES.commandPaletteDialog });
  await expect(dialog).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
});

test('two-step dialog cancels cleanly without posting side effects', async ({ page, v3 }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: NAMES.stopRenderButton }).click();
  const dialog = page.getByRole('dialog', { name: NAMES.twoStepDialog });
  await expect(dialog).toBeVisible();
  const beforeStops = v3.bodiesOf('/api/stop').length;
  await dialog.getByRole('button', { name: NAMES.twoStepCancelButton }).click();
  await expect(dialog).toBeHidden();
  expect(v3.bodiesOf('/api/stop').length).toBe(beforeStops);
});
