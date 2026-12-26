// The controls the readiness pass added, in the browser against the mock backend: preset drift and reset,
// the compare styles and the loupe size, the B / M shortcuts, the audition track, the colour grade, the
// DFM import and the swap pairs. The routes themselves are pinned by app/tests/test_ui2_readiness_glue.py.
import { test, expect, openScreen, readyStudio, PNG_1X1 } from './fixtures.js';

test('a preset reports what changed since it was applied, and Reset puts it back', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('presets-toggle').click();
  await page.getByTestId('preset-builtin-occlusion').click();
  await page.getByTestId('preset-diff-apply').click();
  await expect(page.getByTestId('preset-diff')).toHaveCount(0);
  await expect(page.getByTestId('preset-builtin-dirty')).toHaveCount(0);

  const head = page.getByTestId('section-toggle-atier');
  await head.scrollIntoViewIfNeeded();
  if ((await head.getAttribute('aria-expanded')) !== 'true') await head.click();
  const acc = page.getByTestId('atier-acc-detection');
  await acc.getByRole('button').first().click();
  const grace = acc.getByRole('slider', { name: /Occlusion grace/ });
  await expect(grace).toHaveValue('30');
  await grace.press('ArrowRight');
  await expect(page.getByTestId('preset-builtin-dirty')).toContainText(/Occlusion grace/i);
  await expect(page.getByTestId('preset-builtin-occlusion')).toHaveAttribute('data-dirty', 'true');

  await page.getByTestId('preset-builtin-reset').click();
  await page.getByTestId('preset-diff-apply').click();
  await expect(page.getByTestId('preset-builtin-dirty')).toHaveCount(0);
  await expect(grace).toHaveValue('30');
});

test('compare offers blend and difference, the loupe 3.5x, and B toggles the mask brush', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('mode-compare').click();
  await page.getByTestId('pv-guides').click();
  const styles = page.getByTestId('pv-compare-style');
  await styles.getByRole('radio', { name: 'Alpha blend' }).click();
  await expect(page.getByTestId('pv-blend')).toBeVisible();
  await styles.getByRole('radio', { name: 'Difference' }).click();
  await expect(page.getByTestId('pv-diff')).toBeAttached();
  await styles.getByRole('radio', { name: 'Split wipe' }).click();
  await expect(page.getByTestId('pv-ab')).toContainText('swap');
  await expect(page.getByTestId('pv-loupe-zoom').getByRole('radio', { name: '3.5x' })).toHaveAttribute('aria-checked', 'true');
  await page.keyboard.press('Escape');

  // Click is the default tool, so the brush starts off.
  const brush = page.getByTestId('mask-canvas');
  await expect(brush).toHaveCount(0);
  await page.locator('body').click({ position: { x: 2, y: 2 } });
  await page.keyboard.press('b');
  await expect(brush).toHaveCSS('pointer-events', 'auto');
  await page.keyboard.press('b');
  await expect(brush).toHaveCount(0);
  expect(v2.errors).toEqual([]);
});

test('the audition track loads beside the waveform and M adds a marker', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('audio-audition').click();
  await expect(page.getByTestId('audio-audition-snippet')).toBeEnabled();
  await expect(page.getByTestId('audio-audition-error')).toHaveCount(0);

  await page.locator('body').click({ position: { x: 2, y: 2 } });
  // M marks the playhead, so wait for it: frame 1 already starts a scene. The timeline ignores keys while a question is open,
  // and on a slow runner the preview's question can still be there: press again then.
  await expect(async () => {
    await page.keyboard.press('Home');
    await page.keyboard.press('Shift+ArrowRight');
    await expect(page.getByRole('slider', { name: 'Timeline' })).toHaveAttribute('aria-valuenow', '11', { timeout: 1000 });
  }).toPass({ timeout: 10_000 });
  await page.keyboard.press('m');
  await expect(page.getByTestId('marker-delete')).toBeVisible();
  await page.getByTestId('marker-delete').click();
  expect(v2.errors).toEqual([]);
});

test('a slow answer for the open clip does not undo a move on the timeline; another clip starts at its start', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const release = [];
  await page.route((u) => u.pathname === '/api/target/select', async (route) => {
    const response = await route.fetch();
    await new Promise((go) => release.push(go));
    await route.fulfill({ response });
  });
  const tiles = page.locator('[data-testid="targets"] .tile');
  const playhead = page.getByRole('slider', { name: 'Timeline' });
  const slowlyOpen = async (n) => {
    const answered = page.waitForResponse((r) => r.url().endsWith('/api/target/select'));
    release.length = 0;
    await tiles.nth(n).locator('button').first().click();
    await expect.poll(() => release.length).toBe(1);
    await page.locator('body').click({ position: { x: 2, y: 2 } });
    await page.keyboard.press('Shift+ArrowRight');
    await expect(playhead).not.toHaveAttribute('aria-valuenow', '1');
    release[0]();
    await (await answered).finished();
  };
  await slowlyOpen(0);
  await page.waitForTimeout(500);      // the wrong jump came after the answer
  await expect(playhead).toHaveAttribute('aria-valuenow', '11');
  await slowlyOpen(1);
  await expect(playhead).toHaveAttribute('aria-valuenow', '1');
  await page.unrouteAll({ behavior: 'ignoreErrors' });
  await tiles.first().locator('button').first().click();
  expect(v2.errors).toEqual([]);
});

test('a .cube LUT uploads and is written as lut_path', async ({ page, v2 }) => {
  await openScreen(page, 'studio');
  const head = page.getByTestId('section-toggle-grade');
  await head.scrollIntoViewIfNeeded();
  if ((await head.getAttribute('aria-expanded')) !== 'true') await head.click();
  await page.getByTestId('grade-lut-file').setInputFiles({ name: 'teal.cube', mimeType: 'text/plain', buffer: Buffer.from('LUT_3D_SIZE 2\n') });
  await expect.poll(() => v2.bodiesOf('/api/settings').some((b) => b && String(b.lut_path).endsWith('teal.cube'))).toBe(true);
  await page.getByTestId('grade-reset').click();
  expect(v2.errors).toEqual([]);
});

test('the Models screen lists helper models and imports a DFM', async ({ page, v2 }) => {
  await openScreen(page, 'models');
  await expect(page.getByTestId('models')).toContainText('XSeg occlusion mask');
  await page.getByTestId('models').locator('input[type=file][accept=".dfm"]').setInputFiles({ name: 'e2e_actor.dfm', mimeType: 'application/octet-stream', buffer: Buffer.from('dfm') });
  await expect(page.getByTestId('models')).toContainText('e2e_actor');
  expect(v2.errors).toEqual([]);
});

test('Face Manager pairs a cast face with a captured person', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await openScreen(page, 'faces');
  const pairs = page.getByTestId('swap-pairs');
  await expect(pairs.getByTestId('pair-person').first()).toBeVisible();
  const select = pairs.getByTestId('pair-person').first().getByRole('combobox');
  await select.selectOption('-1');
  await expect(select).toHaveValue('-1');
  await select.selectOption('0');
  await expect(select).toHaveValue('0');
  await page.locator('[data-testid="facemgr-builder"] input[type=file]').first().setInputFiles({ name: 'one.png', mimeType: 'image/png', buffer: PNG_1X1 });
  expect(v2.errors).toEqual([]);
});

// A clip gets a new media id each time it is loaded, so a run from before a
// restart or re-upload carries an id that no entry in the media bin has.
for (const [label, staleId] of [['while loaded', null], ['after the clip was reloaded', 'media-gone']]) test(`History restores a clip marker and its swap pair ${label}`, async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const state = await page.evaluate(() => fetch('/api/state').then((r) => r.json()));
  const target = state.targets[state.selected_target_index];
  const person = 'tp_history_fixture';
  const source = state.source_faces_info.at(-1);
  const index = state.source_faces_info.length - 1;
  const mediaId = target.media_id || target.id;
  // The shared mock's state route only sends the legacy rank arrays.
  await page.route('**/api/state', async (route) => {
    const current = await (await route.fetch()).json();
    await route.fulfill({ json: {
      ...current, target_media_id: mediaId,
      target_person_ids: current.target_faces.map(() => person),
      target_person_source_mapping: {},
    } });
  });
  await page.route('**/api/history', (route) => route.fulfill({ json: { entries: [{
    id: 171, time: 1700000000, target: target.name, outputs: ['checkpoint.mp4'],
    settings: {
      target_media_id: staleId || mediaId,
      enhancer: 'GPEN 256', restorer_2: 'GFPGAN', expression_pipeline_position: 'after_first_restorer',
      target_person_source_mapping: { [person]: source.id },
      clip_timeline: { markers: [17], overrides: [], curves: {} },
    },
  }] } }));
  await page.reload();
  await openScreen(page, 'history');
  await page.getByRole('button', { name: 'Apply settings' }).click();
  await expect.poll(() => v2.bodiesOf('/api/settings')).toContainEqual({
    selected_enhancer: 'GPEN 256', restorer_2: 'GFPGAN', expression_pipeline_position: 'after_first_restorer',
  });
  await expect.poll(() => v2.bodiesOf('/api/target/context').some(
    (request) => request.target_person_source_mapping?.[person] === index,
  )).toBe(true);
  await openScreen(page, 'studio');
  await expect(page.getByRole('button', { name: 'Jump to marker at frame 17' })).toBeVisible();
  expect(v2.errors).toEqual([]);
});

test('the Models tabs change the address, so Alt+M works again after switching back', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.keyboard.press('Alt+m');
  await expect(page.getByTestId('model-center')).toBeVisible();
  await page.getByTestId('models-tab-models').click();
  await expect(page.getByTestId('model-center')).toHaveCount(0);
  expect(new URL(page.url()).hash).toBe('#/models');
  await page.keyboard.press('Alt+m');
  await expect(page.getByTestId('model-center')).toBeVisible();
});

test('Settings shows the network sharing switch', async ({ page }) => {
  await openScreen(page, 'settings');
  await page.goto('#/settings?q=server_share');
  await expect(page.getByTestId('settings-engine').locator('[data-sb-row]')).toHaveCount(1);
});
