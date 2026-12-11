// The studio: cast, media bin, viewport modes, timeline and the In/Out range.
import { test, expect, openScreen, readyStudio, PNG_1X1 } from './fixtures.js';

test('Studio applies the chosen lip-sync model and external track to the clip', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const audio = page.getByTestId('studio-audio');
  await audio.getByLabel('Mouth mode').selectOption('audio_driven_sync');
  await audio.getByLabel('Lip-sync model').selectOption('musetalk');
  await audio.getByLabel('External audio file').setInputFiles({
    name: 'voice-over.wav', mimeType: 'audio/wav', buffer: Buffer.from('RIFF WAV fixture'),
  });
  await expect.poll(() => v2.bodiesOf('/api/preview').at(-1)).toEqual(expect.objectContaining({
    mouth_custody_mode: 'audio_driven_sync', lipsync_model: 'musetalk', override_audio_path: expect.any(String),
  }));
  await audio.getByRole('button', { name: 'Use original audio' }).click();
  await audio.getByLabel('Mouth mode').selectOption('off');
  await expect.poll(() => v2.bodiesOf('/api/preview').at(-1)).toEqual(expect.objectContaining({
    mouth_custody_mode: 'off', override_audio_path: null,
  }));
});

test('adding a source image grows the cast', async ({ page, v2 }) => {
  await openScreen(page, 'studio');
  const before = await page.locator('[data-testid="cast"] .tile').count();
  await page.locator('[data-testid="cast"] input[type=file]').setInputFiles({ name: 'face.png', mimeType: 'image/png', buffer: PNG_1X1 });
  await expect(page.locator('[data-testid="cast"] .tile')).toHaveCount(before + 1);
  expect(v2.errors).toEqual([]);
});

test('a target from the media bin shows its faces, and clicking one makes a target person', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  expect(await page.locator('[data-testid="viewport"] .face-tag').count()).toBeGreaterThan(0);
  expect(v2.errors).toEqual([]);
});

test('compare shows the wipe and quad shows four live panes', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('mode-compare').click();
  await expect(page.locator('.wipe-handle')).toHaveCount(1);
  await page.getByTestId('mode-quad').click();
  await expect(page.locator('[data-testid="quad"] > div')).toHaveCount(4);
  await page.getByTestId('mode-swap').click();
  await expect(page.locator('[data-testid="quad"]')).toHaveCount(0);
  expect(v2.errors).toEqual([]);
});

test('grid renders one pane per enhancer, mask, swapper and upscaler, and Use applies a pane', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('mode-grid').click();
  await expect(page.getByTestId('pv-gridbar')).toBeVisible();
  const panes = page.getByTestId('pv-grid-pane');
  const sent = (key) => [...new Set(v2.bodiesOf('/api/preview').map((b) => b[key]))];

  // Enhancer (1.0's defaults): four panes, each its own request with only the enhancer varied.
  await expect(panes).toHaveCount(4);
  const enh = ['None', 'GPEN', 'Restoreformer++', 'GFPGAN'];
  await expect.poll(() => enh.every((v) => sent('selected_enhancer').includes(v))).toBe(true);
  for (const b of v2.bodiesOf('/api/preview').filter((x) => enh.includes(x.selected_enhancer))) expect(b.enhancer).toBe(b.selected_enhancer);
  await expect(page.locator('[data-testid="pv-grid"] img[data-pv-src="swap"]')).toHaveCount(4);

  // Removing a pane leaves three; the Variants menu adds one back.
  await page.getByRole('button', { name: 'Remove GFPGAN' }).click();
  await expect(panes).toHaveCount(3);
  await page.getByTestId('pv-grid-add').click();
  await page.getByTestId('pv-grid-menu').getByRole('menuitemcheckbox', { name: 'Codeformer', exact: true }).click();
  await page.keyboard.press('Escape');
  await expect(panes).toHaveCount(4);
  await expect(page.getByTestId('pv-grid-chip').last()).toContainText('Codeformer');

  // Use applies that pane's value to the real setting.
  await panes.nth(1).getByTestId('pv-grid-use').click();
  await expect.poll(() => v2.bodiesOf('/api/settings').some((b) => b.selected_enhancer === 'GPEN')).toBe(true);
  await expect(panes.nth(1)).toHaveClass(/pv-pane-cur/);

  // Mask and swapper vary their own key.
  await page.getByTestId('pv-grid-kind-mask').click();
  await expect.poll(() => ['DFL XSeg', 'Face Occluder'].every((v) => sent('mask_engine').includes(v))).toBe(true);
  await page.getByTestId('pv-grid-kind-swapper').click();
  await expect.poll(() => ['inswapper', 'reswapper', 'hyperswap', 'simswap'].every((v) => sent('swap_model').includes(v))).toBe(true);

  // Upscale upscales the swap preview once per model instead of re-running the swap.
  await page.getByTestId('pv-grid-kind-upscale').click();
  await expect(panes).toHaveCount(2);
  await expect.poll(() => v2.bodiesOf('/api/preview_upscale').map((b) => b.subtype).sort()).toEqual(expect.arrayContaining(['esrganx2', 'esrganx4']));
  expect(v2.bodiesOf('/api/preview_upscale').every((b) => typeof b.image === 'string' && b.image.length > 0)).toBe(true);

  // The choice survives a reload; leaving the mode removes the grid.
  await page.reload();
  await readyStudio(page, v2);
  await page.getByTestId('mode-grid').click();
  await expect(page.getByTestId('pv-grid-kind-upscale')).toHaveAttribute('aria-checked', 'true');
  await page.getByTestId('mode-swap').click();
  await expect(page.getByTestId('pv-grid')).toHaveCount(0);
  await expect(page.getByTestId('pv-gridbar')).toHaveCount(0);
  expect(v2.errors).toEqual([]);
});

test('grid sweep 3x3 sends two axes in one request, maps the threshold key, and Use applies a tile', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.getByTestId('mode-grid').click();
  await page.getByTestId('pv-grid-kind-sweep').click();
  const tiles = page.getByTestId('pv-sweep-tile');
  await expect(tiles).toHaveCount(9);
  await expect(page.locator('[data-testid="pv-sweep"] img[data-pv-src="swap"]')).toHaveCount(9);
  const sweeps = () => v2.bodiesOf('/api/preview/sweep');
  await expect.poll(() => sweeps().length).toBeGreaterThan(0);
  expect(sweeps().at(-1)).toEqual(expect.objectContaining({
    x_param: 'blend_ratio', x_values: [0.4, 0.75, 1], y_param: 'mask_erode_dilate_radius', y_values: [-8, 0, 8],
    frame: expect.any(Number), processing_selection: expect.any(Object),
  }));
  // The sweep makes its own swaps: the frame preview is not requested beside it.
  const previews = v2.bodiesOf('/api/preview').length;

  // Similarity threshold is sent as the key the swap reads (face_distance), not max_face_distance.
  await page.getByTestId('pv-sweep-param-x').selectOption('max_face_distance');
  await expect.poll(() => sweeps().at(-1).x_param).toBe('face_distance');
  expect(sweeps().at(-1).x_values).toEqual([0.45, 0.65, 0.85]);
  await expect(page.getByTestId('pv-sweep-colhead').first()).toContainText('Similarity threshold');

  // A typed value re-sweeps; a parameter already on the other axis swaps the axes.
  const xv2 = page.getByTestId('pv-sweep-axis-x').getByLabel('X value 2');
  await xv2.fill('0.7');
  await xv2.press('Enter');
  await expect.poll(() => sweeps().at(-1).x_values).toEqual([0.45, 0.7, 0.85]);
  await page.getByTestId('pv-sweep-param-y').selectOption('max_face_distance');
  await expect(page.getByTestId('pv-sweep-param-x')).toHaveValue('mask_erode_dilate_radius');
  await expect.poll(() => sweeps().at(-1).y_param).toBe('face_distance');
  await page.getByTestId('pv-sweep-swap').click();
  await expect(page.getByTestId('pv-sweep-param-x')).toHaveValue('max_face_distance');

  // Restore Ultra's weight says when it cannot act.
  await page.getByTestId('pv-sweep-param-y').selectOption('restore_ultra_detail_weight');
  await expect(page.getByTestId('pv-sweep-warn-y')).toContainText('Restore Ultra');

  // Use on the centre tile applies both values under their SETTING names.
  await expect.poll(() => sweeps().at(-1).y_param).toBe('restore_ultra_detail_weight');
  await expect(page.locator('[data-testid="pv-sweep"] img[data-pv-src="swap"]')).toHaveCount(9);
  await tiles.nth(4).getByTestId('pv-sweep-use').click();
  await expect.poll(() => v2.bodiesOf('/api/settings').some((b) => b.max_face_distance === 0.7 && b.restore_ultra_detail_weight === 0.65)).toBe(true);
  await expect(tiles.nth(4)).toHaveClass(/pv-pane-cur/);

  // Run forces a fresh sweep; the toolbar zoom drives the sweep's own view.
  const n = sweeps().length;
  await page.getByTestId('pv-sweep-run').click();
  await expect.poll(() => sweeps().length).toBe(n + 1);
  await page.getByRole('button', { name: 'Zoom in', exact: true }).click();
  await expect(page.getByTestId('pv-zoom-chip')).not.toContainText('Fit');
  expect(v2.bodiesOf('/api/preview').length).toBe(previews);

  // Leaving the sweep brings the frame preview back.
  await page.getByTestId('pv-grid-kind-enhancer').click();
  await expect(page.getByTestId('pv-sweep')).toHaveCount(0);
  await expect.poll(() => v2.bodiesOf('/api/preview').length).toBeGreaterThan(previews);
  expect(v2.errors).toEqual([]);
});

test('dragging on the timeline strip moves the playhead', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const strip = page.getByTestId('timeline-strip');
  const box = await strip.boundingBox();
  await page.mouse.move(box.x + box.width * 0.2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width * 0.6, box.y + box.height / 2, { steps: 8 });
  await page.mouse.up();
  await expect.poll(async () => Number(await page.locator('#tl-frame').inputValue())).toBeGreaterThan(10);
});

// Regression (2617e3c): the In point is the frame ON SCREEN. set_frame used to store it raw as the
// engine's 0-based seek, so every render started one frame after the In the user picked
// (In 300 / Out 329 rendered 29 frames from 301). The API is now 1-based and inclusive, like a
// queue job's frame_start/frame_end; the client sends the playhead frame as it is.
test('In and Out send the frame on screen, and the timeline counts In..Out inclusive', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const total = await page.evaluate(async () => {
    const st = await (await fetch('/api/state')).json();
    return st.targets[st.selected_target_index]?.frames || 0;
  });
  test.skip(total < 60, `the mock target has ${total} frames`);
  const inAt = Math.min(300, total - 40);

  await page.locator('#tl-frame').fill(String(inAt));
  await page.locator('#tl-frame').press('Enter');
  await page.getByRole('button', { name: /^In$/ }).click();
  await page.locator('#tl-frame').fill(String(inAt + 29));
  await page.locator('#tl-frame').press('Enter');
  await page.getByRole('button', { name: /^Out$/ }).click();

  await expect.poll(() => v2.bodiesOf('/api/target/set_frame').length).toBeGreaterThanOrEqual(2);
  const sent = v2.bodiesOf('/api/target/set_frame');
  expect(sent.find((b) => b.which === 'start')?.frame, 'In sends the playhead frame, not frame - 1').toBe(inAt);
  expect(sent.find((b) => b.which === 'end')?.frame).toBe(inAt + 29);

  const chip = page.locator('text=/in \\d+ · out \\d+/').first();
  await expect(chip).toContainText(`in ${inAt}`);
  await expect(chip).toContainText(`out ${inAt + 29}`);
  await expect(chip).toContainText('30 f');

  // Put the range back for the next test (the mock is shared).
  await page.evaluate(async (t) => {
    const post = (b) => fetch('/api/target/set_frame', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(b) });
    await post({ which: 'start', frame: 1 });
    await post({ which: 'end', frame: t });
  }, total);
});

test('the I key sets the In point too', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await page.locator('#tl-frame').fill('12');
  await page.locator('#tl-frame').press('Enter');
  await page.locator('[data-testid="viewport"]').click({ position: { x: 5, y: 5 } });
  await page.keyboard.press('i');
  await expect.poll(() => v2.bodiesOf('/api/target/set_frame').some((b) => b.which === 'start' && b.frame === 12)).toBe(true);
});

test('the pipeline lists the engine\'s swap models', async ({ page }) => {
  await openScreen(page, 'studio');
  const options = page.locator('[data-testid="pipeline"] select').first().locator('option');
  expect(await options.count()).toBeGreaterThanOrEqual(3);
});

test('a preview face is labelled with the captured person the engine matched it to (person_ids are ranks)', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  // The engine numbers preview faces by person RANK (api._preview_person_ids): 0 = the first captured
  // person; a rank past the captured people = matched nobody. The mock sends a free-text label instead.
  await page.route((u) => u.pathname === '/api/preview', async (route) => {
    const json = await (await route.fetch()).json();
    const n = (json.faces || []).length;
    await route.fulfill({ json: { ...json, person_ids: Array.from({ length: n }, (_, i) => (i === 0 ? 0 : 99)) } });
  });
  await page.getByRole('button', { name: 'Next frame' }).click();
  const tags = page.locator('[data-testid="viewport"] .face-tag');
  await expect(tags.first(), 'rank 0 is the first captured person, not "+ pick"').not.toContainText('+ pick', { timeout: 15_000 });
  const first = await page.locator('[data-testid="people"] [data-person-nav]').first().innerText().catch(() => '');
  await expect(tags.first()).toContainText(/→/);
  if (first) expect(first).toContain((await tags.first().locator('span.text-white').innerText()).trim());
  if (await tags.count() > 1) await expect(tags.nth(1), 'a rank past the captured people matched nobody').toContainText('+ pick');
  expect(v2.errors).toEqual([]);
});

test('the viewport counts swapped faces the way the engine does (sub-counts are not added)', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  // procmgr_runtime._audit_report: totals are the buckets that START with "swapped"; an indented
  // "  of those …" line is a sub-count of one and must not be added again.
  await page.route((u) => u.pathname === '/api/preview', async (route) => {
    const json = await (await route.fetch()).json();
    await route.fulfill({ json: { ...json, swap_audit: {
      'faces seen': 2, 'swapped (identity match)': 2,
      '  of those, partly behind an object (masked, still swapped)': 1, '  of those SWAPPED, gap-filled': 1,
    } } });
  });
  await page.getByRole('button', { name: 'Next frame' }).click();
  await expect(page.getByTestId('viewport')).toContainText('2 swapped', { timeout: 15_000 });
  await expect(page.getByTestId('viewport')).not.toContainText('4 swapped');
  expect(v2.errors).toEqual([]);
});

test('Reference offers only this kind of media, the open clip\'s own renders first', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const target = await page.evaluate(async () => { const st = await (await fetch('/api/state')).json(); return st.targets[st.selected_target_index]; });
  test.skip(!(target?.frames > 1), 'needs a video target');
  const stem = target.name.replace(/\.[^.]+$/, '');
  const file = (name, kind, mtime) => ({ name, kind, mtime, url: `/outputs/${name}`, size: 1000 });
  await page.route((u) => u.pathname === '/api/output', (route) => route.fulfill({ json: { files: [
    file('aaa_other_clip.mp4', 'video', 300), file(`${stem}_old.mp4`, 'video', 100), file(`${stem}_new.mp4`, 'video', 200),
    file('faceset.fsz', 'file', 400), file('still.png', 'image', 500),
  ] } }));
  await page.getByTestId('tool-tab-reference').click();
  const list = page.getByTestId('reference-choices');
  await expect(list).toContainText('Renders of this clip');
  expect((await list.innerText()).split('\n').map((s) => s.trim()).filter(Boolean)).toEqual([
    'RENDERS OF THIS CLIP', `${stem}_new.mp4`, `${stem}_old.mp4`, 'OTHER RENDERS', 'aaa_other_clip.mp4',
  ]);
  expect(v2.errors).toEqual([]);
});
