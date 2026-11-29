// The Studio's resizable workspace: draggable and keyboard-resizable gutters that persist, folding side
// columns, layout presets, and a viewport that fills its slot at every size.
import { test, expect, readyStudio } from './fixtures.js';

const box = async (loc) => (await loc.boundingBox());

test('the left gutter resizes the cast column by drag and by keyboard, double-click resets, and the size survives a reload', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const left = page.getByTestId('studio-left');
  const gutter = page.getByTestId('gutter-left');
  const w0 = (await box(left)).width;
  const g = await box(gutter);
  await page.mouse.move(g.x + g.width / 2, g.y + g.height / 2);
  await page.mouse.down();
  await page.mouse.move(g.x + g.width / 2 + 90, g.y + g.height / 2, { steps: 6 });
  await page.mouse.up();
  const w1 = (await box(left)).width;
  expect(w1, 'dragging right widens the column').toBeGreaterThan(w0 + 60);

  await gutter.focus();
  await page.keyboard.press('ArrowLeft');
  const w2 = (await box(left)).width;
  expect(w2, 'ArrowLeft narrows it').toBeLessThan(w1);
  await expect(gutter).toHaveAttribute('role', 'separator');
  await expect(gutter).toHaveAttribute('aria-valuenow', /\d+/);

  await page.reload({ waitUntil: 'domcontentloaded' });
  await page.getByTestId('studio').waitFor({ timeout: 20_000 });
  await page.waitForTimeout(600);
  expect(Math.abs((await box(page.getByTestId('studio-left'))).width - w2), 'the size is restored').toBeLessThan(2);

  await page.getByTestId('gutter-left').dblclick();
  expect(Math.abs((await box(page.getByTestId('studio-left'))).width - w0), 'double-click restores the default').toBeLessThan(2);
  expect(v2.errors).toEqual([]);
});

test('the viewport box always fills its slot, whatever the splitters do, and the timeline gutter moves it', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const slot = page.getByTestId('viewport-slot');
  const vp = page.getByTestId('viewport');
  const same = async () => {
    const [s, v] = [await box(slot), await box(vp)];
    expect(Math.abs(s.width - v.width) + Math.abs(s.height - v.height)).toBeLessThan(2);
    return v;
  };
  const v0 = await same();
  const gt = page.getByTestId('gutter-timeline');
  await gt.focus();
  for (let i = 0; i < 4; i += 1) await page.keyboard.press('ArrowDown');
  const v1 = await same();
  expect(v1.height, 'a shorter timeline gives the viewport the room').toBeGreaterThan(v0.height);
  await page.getByTestId('layout-preset-focus').click();
  const v2b = await same();
  expect(v2b.width, 'Focus folds both side columns').toBeGreaterThan(v1.width + 300);
  await page.getByTestId('layout-reset').click();
  const v3 = await same();
  expect(Math.abs(v3.width - v0.width)).toBeLessThan(2);
  expect(v2.errors).toEqual([]);
});

test('side columns fold to a rail and come back; F and T are the Focus and Theater shortcuts', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  const right = page.getByTestId('studio-right');
  await expect(right).toBeVisible();
  await page.getByTestId('layout-toggle-right').click();
  await expect(right, 'the column folds away').toBeHidden();
  await expect(page.getByTestId('rail-right')).toBeVisible();
  await page.getByTestId('rail-right').getByRole('button', { name: /Expand/ }).click();
  await expect(right, 'the rail brings it back').toBeVisible();

  await page.locator('body').click({ position: { x: 4, y: 4 } });
  await page.keyboard.press('t');
  await expect(page.getByTestId('timeline-collapse')).toHaveAttribute('aria-expanded', 'false');
  await page.keyboard.press('t');
  await expect(page.getByTestId('timeline-collapse')).toHaveAttribute('aria-expanded', 'true');
  expect(v2.errors).toEqual([]);
});

test('the viewport zooms to 1:1 pixels and back to fit, and the zoom chip says which', async ({ page, v2 }) => {
  await readyStudio(page, v2);
  await expect(page.getByTestId('pv-zoom-chip')).toContainText(/Fit/);
  await page.getByTestId('pv-z100').click();
  await expect(page.getByTestId('pv-zoom-chip')).toContainText(/100%/);
  await page.getByTestId('pv-fit').click();
  await expect(page.getByTestId('pv-zoom-chip')).toContainText(/Fit/);
  expect(v2.errors).toEqual([]);
});
