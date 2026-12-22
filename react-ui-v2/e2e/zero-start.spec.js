// The whole job from an empty engine, through the page only: add media, add a face, pick the person,
// see the preview, pass the pre-flight, start. The mock is shared and this test empties it, so the
// file is named to run last.
import { test, expect, openScreen, stopEverything, PNG_1X1 } from './fixtures.js';

test('an empty engine to a running render, using only the page', async ({ page, v2 }) => {
  await openScreen(page);
  await page.evaluate(async () => {
    for (const p of ['/api/target/clear_faces', '/api/target/clear', '/api/source/clear']) {
      const r = await fetch(p, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: '{}' });
      if (!r.ok) throw new Error(`${p}: ${r.status}`);
    }
  });
  await page.reload();
  await expect(page.getByRole('button', { name: 'Choose media' })).toBeVisible();
  await expect(page.locator('[data-testid="cast"] .tile')).toHaveCount(0);
  await expect(page.getByTestId('run-start')).toBeDisabled();

  await page.locator('[data-testid="targets"] input[type=file]').setInputFiles({ name: 'clip.mp4', mimeType: 'video/mp4', buffer: PNG_1X1 });
  await expect(page.locator('[data-testid="targets"] .st-trow')).toHaveCount(1);
  await page.locator('[data-testid="cast"] input[type=file]').first().setInputFiles({ name: 'face.png', mimeType: 'image/png', buffer: PNG_1X1 });
  await expect(page.locator('[data-testid="cast"] .tile').first()).toBeVisible();

  const tag = page.locator('[data-testid="viewport"] .face-tag').first();
  await expect(tag).toContainText('+ pick', { timeout: 15_000 });
  await tag.click();
  await expect(page.locator('[data-testid="people"] select').first()).toBeVisible();
  await expect.poll(() => v2.posted('/api/preview')).toBe(true);
  await expect.poll(() => v2.posted('/api/render/preflight')).toBe(true);

  await expect(page.getByTestId('run-start')).toBeEnabled();
  await page.getByTestId('run-start').click();
  await expect.poll(() => v2.posted('/api/swap')).toBe(true);
  await expect(page.getByTestId('run-stop').first()).toBeVisible();
  await stopEverything(page);
  expect(v2.errors).toEqual([]);
});
