// Stage 6 in the browser (mock backend): the A-tier panel's presets and accordions write /api/settings,
// the inspector's Mask / Tracker modes ask /api/preview for diagnostics and draw them on the viewport
// (below the mask brush), and a scene marker on the timeline keys a scene parameter that the preview
// request then carries. The mock's diagnostics are drawn stand-ins in the engine's shape; the real
// mattes are pinned by app/tests/test_stage6_atier_controls.py.
import { test, expect, readyStudio } from './fixtures.js';

test('A-tier presets, accordions, diagnostic overlays and scene keyframe markers', async ({ page, v2 }) => {
  await readyStudio(page, v2);

  await test.step('a preset writes its patch to /api/settings', async () => {
    const head = page.getByTestId('section-toggle-atier');
    await head.scrollIntoViewIfNeeded();
    if ((await head.getAttribute('aria-expanded')) !== 'true') await head.click();
    await page.getByTestId('atier-preset-extreme').click();
    await expect.poll(() => v2.bodiesOf('/api/settings').some((b) => b && b.occlusion_grace_frames === 30 && b.track_hold_distance === 1.05)).toBe(true);
  });

  await test.step('an accordion opens and its controls write the engine keys', async () => {
    const acc = page.getByTestId('atier-acc-detection');
    await acc.getByRole('button').first().click();
    await expect(acc).toContainText('Occlusion grace');
    await expect(page.getByTestId('atier-hysteresis')).toBeVisible();
    await expect(page.getByTestId('atier-multi-angle')).toBeVisible();
    await page.getByTestId('atier-acc-geometry').getByRole('button').first().click();
    await expect(page.getByTestId('atier-trt')).toBeVisible();
  });

  await test.step('Mask overlay: diagnostics requested and drawn', async () => {
    await page.getByTestId('inspect-mask').click();
    await expect.poll(() => v2.bodiesOf('/api/preview').some((b) => b && b.diagnostics === true)).toBe(true);
    await expect(page.getByTestId('pv-diag-mask')).toBeVisible();
    await expect(page.getByTestId('pv-diag-legend')).toContainText(/XSeg/i);
    await expect(page.getByTestId('inspect-mask')).toHaveAttribute('aria-checked', 'true');
  });

  await test.step('Tracker HUD: track id, similarity, lock state and pose', async () => {
    await page.getByTestId('inspect-hud').click();
    const face = page.getByTestId('pv-diag-face').first();
    await expect(face).toHaveAttribute('data-lock', 'ACQUIRED');
    await expect(page.getByTestId('pv-diag-hud')).toContainText(/track 3/);
    await expect(page.getByTestId('pv-diag-hud')).toContainText(/yaw/);
    await expect(page.getByTestId('pv-diag-mask')).toHaveCount(0);
  });

  await test.step('Final and Wipe turn the diagnostics off', async () => {
    await page.getByTestId('inspect-wipe').click();
    await expect(page.getByTestId('pv-diag-hud')).toHaveCount(0);
    await page.getByTestId('inspect-final').click();
    await expect(page.getByTestId('inspect-final')).toHaveAttribute('aria-checked', 'true');
    await expect(page.getByTestId('pv-diag-hud')).toHaveCount(0);
  });

  await test.step('a scene marker locks a parameter that the preview then carries', async () => {
    const mark = page.getByTestId('scene-mark-0');
    test.skip(!(await mark.count()), 'the first mock target is not a video');
    await mark.click();
    const panel = page.getByTestId('scene-key-panel');
    await expect(panel).toBeVisible();
    const row = panel.getByTestId('scene-param-color_mode');
    await row.getByRole('radio', { name: /Lock/ }).click();
    await row.locator('select').selectOption('RCT');
    await expect(mark).toHaveClass(/keyed/);
    await expect.poll(() => v2.bodiesOf('/api/preview').some((b) => b && b.stage4_color_mode === 'RCT')).toBe(true);
    await row.getByRole('radio', { name: /Clip/ }).click();
    await expect(mark).not.toHaveClass(/keyed/);
  });

  expect(v2.errors, v2.errors.join('\n')).toEqual([]);
});
