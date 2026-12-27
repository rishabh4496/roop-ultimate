// Core workstation workflow E2E specs for React UI 3.0.
// Selects elements by role/accessible name and contract host data-testids only.
import { expect, PNG_1X1, test } from './fixtures';
import { HOST_TEST_IDS, NAMES } from './names';

async function dismissAutoConsent(page: import('@playwright/test').Page): Promise<void> {
  const cancel = page.getByTestId('two-step-cancel');
  if (await cancel.waitFor({ state: 'visible', timeout: 1500 }).then(() => true, () => false)) {
    await cancel.click();
    await expect(cancel).toBeHidden();
  }
}

test('cold start: add source, add target, pick face, preview consent, scrub, set in/out, start/pause/resume/stop', async ({ page, v3 }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await expect(page.getByTestId(HOST_TEST_IDS.viewport)).toBeVisible();

  // Each new scope asks for permission 220 ms after the last change, so on a slow machine one question can follow another at once.
  // Answer only one that waits for an answer, never wait for "no question", and let the blocked click come back here for the next.
  const consentDialog = page.getByRole('alertdialog', { name: NAMES.twoStepDialog }).last(); // the one before may still be fading out
  const waiting = consentDialog.filter({ has: page.locator('[data-testid="two-step"][data-state="armed"]') });
  let asked = 0;
  await page.addLocatorHandler(consentDialog, async () => {
    if (!(await waiting.count())) return;
    const answered = await waiting.getByRole('button', { name: NAMES.twoStepConfirmButton }).click({ timeout: 2000 }).then(() => true, () => false);
    if (answered) asked += 1;
  }, { noWaitAfter: true });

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

  // The picked face is previewed, and only with permission.
  const timeline = page.getByRole('slider', { name: NAMES.timelineSlider });
  const lastPost = (path: string) => v3.posts.findLastIndex((p) => p.path === path);
  await expect(async () => {
    await expect(timeline).toBeVisible();
    expect(lastPost('/api/preview')).toBeGreaterThan(lastPost('/api/target/use_face'));
    await timeline.focus(); // does nothing until the answered question has closed: the page behind it is inert
    await expect(timeline).toBeFocused({ timeout: 1000 });
  }).toPass({ timeout: 20_000 });
  expect(asked).toBeGreaterThan(0);
  expect(v3.posted('/api/preview/authorize')).toBe(true);
  expect(v3.bodiesOf('/api/preview').at(-1)).toMatchObject({ preview_consent_id: 'e2e-v3-preview-consent' });
  await page.removeLocatorHandler(consentDialog);

  // Scrub timeline via guaranteed role="slider" named "Timeline"
  const beforeFrame = Number(await timeline.getAttribute('aria-valuenow'));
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

  // Render lifecycle: start (with consent) -> pause -> resume -> stop
  await page.getByRole('button', { name: NAMES.startRenderButton }).click();
  const renderConsent = page.getByRole('alertdialog', { name: NAMES.twoStepDialog });
  await expect(renderConsent).toBeVisible();
  await renderConsent.getByRole('button', { name: NAMES.twoStepConfirmButton }).click();
  await expect(renderConsent).toBeHidden();
  await expect.poll(() => v3.posted('/api/swap')).toBe(true);
  await page.getByRole('tab', { name: 'Render' }).click();
  await page.getByRole('button', { name: 'Head angles' }).click();
  await expect(page.getByText('Turned').first()).toBeVisible();
  await page.getByRole('button', { name: NAMES.pauseRenderButton }).click();
  await expect.poll(() => v3.posted('/api/pause')).toBe(true);
  await page.getByRole('button', { name: NAMES.resumeRenderButton }).click();
  const resumeConsent = page.getByRole('alertdialog', { name: NAMES.twoStepDialog });
  await expect(resumeConsent).toBeVisible();
  await resumeConsent.getByRole('button', { name: NAMES.twoStepConfirmButton }).click();
  await expect(resumeConsent).toBeHidden();
  await expect.poll(() => v3.posted('/api/resume')).toBe(true);
  await page.getByRole('button', { name: NAMES.stopRenderButton }).click();
  await expect.poll(() => v3.posted('/api/stop')).toBe(true);
});

test('a question that follows another at once can be answered', async ({ page, v3 }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  const add = async (name: string) => {
    const before = v3.posts.filter((p) => p.path === '/api/source/add').length;
    await page.getByLabel(NAMES.addSourceInputLabel).setInputFiles({ name, mimeType: 'image/png', buffer: PNG_1X1 });
    await expect.poll(() => v3.posts.filter((p) => p.path === '/api/source/add').length).toBe(before + 1);
  };
  await add('one.png');
  const question = page.getByRole('alertdialog', { name: NAMES.twoStepDialog }).last();
  await expect(question).toBeVisible();
  // The cast changes under the open question, so the same question is asked again when this one is answered.
  await add('two.png');
  await page.waitForTimeout(600);
  await question.getByRole('button', { name: NAMES.twoStepConfirmButton }).click();
  await expect(question.getByTestId('two-step')).toHaveAttribute('data-state', 'armed');
  await question.getByRole('button', { name: NAMES.twoStepConfirmButton }).click();
  await expect(question).toBeHidden();
  await expect.poll(() => v3.posted('/api/preview')).toBe(true);
});

test('roto canvas: add, drag, and keyboard-nudge a vertex', async ({ page }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await dismissAutoConsent(page);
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
  const consentDialog = page.getByRole('alertdialog', { name: NAMES.twoStepDialog });
  await expect(consentDialog).toBeVisible();
  await consentDialog.getByTestId('two-step-cancel').click();
  await expect(consentDialog).toBeHidden();
  await page.getByRole('button', { name: NAMES.open3dInspectorButton }).click();
  await expect(page.getByTestId(HOST_TEST_IDS.meshInspector)).toBeVisible();
  await expect(page.getByTestId(HOST_TEST_IDS.meshInspector)).toContainText('Built-in fallback head');
});

test('upscale grid and parameter sweep trigger engine requests', async ({ page, v3 }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  const consentDialog = page.getByRole('alertdialog', { name: NAMES.twoStepDialog });
  await expect(consentDialog).toBeVisible();
  await consentDialog.getByRole('button', { name: NAMES.twoStepConfirmButton }).click();
  await expect(consentDialog).toBeHidden();
  await expect.poll(() => v3.posted('/api/preview/authorize')).toBe(true);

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
    socket.send({ event: 'hello', processing: false, fps: 0, fps_now: 0 });
  });

  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: NAMES.terminalButton }).click();
  const hud = page.getByTestId(HOST_TEST_IDS.telemetryHud);
  await expect(hud).toBeVisible();
  const before = await hud.screenshot({ animations: 'disabled' });

  for (let i = 1; i <= 15; i += 1) {
    if (socket.send) {
      socket.send({
        event: 'progress',
        processing: true,
        fps: 10 + i * 1.5,
        fps_now: 12 + i * 1.8,
        dashboard: {
          system: {
            gpu_util_pct: 40 + (i % 50),
            gpu_mem_used_gb: 4 + i * 0.25,
          },
        },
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
  await dismissAutoConsent(page);
  await page.getByRole('button', { name: NAMES.commandPaletteButton }).click();
  const dialog = page.getByRole('dialog', { name: NAMES.commandPaletteDialog });
  await expect(dialog).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(dialog).toBeHidden();
});

test('two-step dialog cancels cleanly without posting side effects', async ({ page, v3 }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  const dialog = page.getByRole('alertdialog', { name: NAMES.twoStepDialog });
  await expect(dialog).toBeVisible();
  const beforeAuthorizations = v3.bodiesOf('/api/preview/authorize').length;
  await dialog.getByRole('button', { name: NAMES.twoStepCancelButton }).click();
  await expect(dialog).toBeHidden();
  expect(v3.bodiesOf('/api/preview/authorize').length).toBe(beforeAuthorizations);
});

test('an import names the files the engine refused, with the reasons, and counts the rest', async ({ page }) => {
  let source: object = { errors: [{ file: 'noface.png', message: 'no face found' }], unsupported: ['odd.bmp'] };
  let target: object = { rejected: [{ path: 'C:/clips/broken.mp4', why: 'cannot be opened' }] };
  await page.route((u) => u.pathname === '/api/source/add', (route) => route.fulfill({ json: source }));
  await page.route((u) => u.pathname === '/api/target/add_path', (route) => route.fulfill({ json: target }));
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await dismissAutoConsent(page);
  const notice = (text: string) => expect(page.getByRole('log', { name: 'Messages' }).getByText(text)).toBeVisible();
  const png = (name: string) => ({ name, mimeType: 'image/png', buffer: PNG_1X1 });
  const addFaces = (...names: string[]) => page.getByLabel(NAMES.addSourceInputLabel).setInputFiles(names.map(png));
  const addPaths = async (paths: string) => {
    await page.getByRole('button', { name: 'More for clips' }).click();
    await page.getByRole('menuitem', { name: 'Add by path' }).click();
    await page.getByLabel('Path on this computer').fill(paths);
    await page.getByRole('button', { name: 'Add', exact: true }).click();
  };

  await addFaces('a.png', 'b.png', 'noface.png', 'odd.bmp');
  await notice('Not added: noface.png (no face found), odd.bmp (not a picture or faceset)');
  await notice('Added 2 files to the cast');
  await addPaths('C:/clips/a.mp4;C:/clips/b.mp4;C:/clips/broken.mp4');
  await notice('Not added: C:/clips/broken.mp4 (cannot be opened)');
  await notice('Added 2 targets by path');

  source = {}; target = {};
  await addFaces('c.png');
  await notice('Added 1 file to the cast');
  await addPaths('C:/clips/c.mp4');
  await notice('Added 1 target by path');
});
