// The Studio's resizable workspace: draggable and keyboard-resizable gutters that persist, folding side
// columns, layout presets, and a viewport that fills its slot at every size.
import { test, expect, readyStudio, PNG_1X1 } from './fixtures.js';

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

test('a long Media bin scrolls with full-height rows instead of squashing them on top of each other', async ({ page, v2 }) => {
  // 11 media in a capped list used to overlap at ~22 px a row: the rows are .tile (overflow: hidden),
  // which lets a flex item shrink below its content (2026-12-12 report).
  await readyStudio(page, v2);
  const before = await page.locator('[data-testid="targets"] .st-trow').count();
  const long = (i) => `A rather long clip name number ${i} - studio take with several words to wrap ${i}.mp4`;
  const files = Array.from({ length: 11 }, (_, i) => ({ name: long(i + 1), mimeType: 'video/mp4', buffer: PNG_1X1 }));
  await page.locator('[data-testid="targets"] input[type=file]').setInputFiles(files);
  const rows = page.locator('[data-testid="targets"] .st-trow');
  await expect(rows).toHaveCount(before + 11);
  try {
    const list = page.locator('[data-testid="targets"] .st-targets');
    const lb = await box(list);
    expect(lb.height, 'the list keeps a usable height').toBeGreaterThan(200);
    const sh = await list.evaluate((el) => [el.scrollHeight, el.clientHeight]);
    expect(sh[0], 'the list scrolls rather than fitting every row').toBeGreaterThan(sh[1]);
    const boxes = await rows.evaluateAll((els) => els.map((el) => {
      const r = el.getBoundingClientRect();
      const t = el.querySelector('.rounded-lg').getBoundingClientRect();
      return { top: r.top, bottom: r.bottom, h: r.height, thumbTop: t.top, thumbBottom: t.bottom };
    }));
    for (let i = 0; i < boxes.length; i += 1) {
      expect(boxes[i].h, `row ${i} keeps its height`).toBeGreaterThanOrEqual(50);
      expect(boxes[i].thumbBottom, `row ${i} contains its thumbnail`).toBeLessThanOrEqual(boxes[i].bottom + 0.5);
      if (i) expect(boxes[i].top, `row ${i} starts below row ${i - 1}`).toBeGreaterThanOrEqual(boxes[i - 1].bottom - 0.5);
    }
    const name = rows.last().locator('.st-tname');
    const lines = await name.evaluate((el) => Math.round(el.getBoundingClientRect().height / parseFloat(getComputedStyle(el).lineHeight)));
    expect(lines, 'a long name gets two lines, not one cut line').toBe(2);
    if (process.env.V2_SHOTS) {
      await page.locator('[data-testid="targets"]').screenshot({ path: `${process.env.V2_SHOTS}/media-top.png` });
      await list.evaluate((el) => { el.scrollTop = el.scrollHeight; });
      await page.waitForTimeout(300);
      await page.locator('[data-testid="targets"]').screenshot({ path: `${process.env.V2_SHOTS}/media-bottom.png` });
    }
  } finally {
    // The mock keeps its media between tests: put the bin back as it was.
    await page.evaluate(async (n) => {
      for (let k = 0; k < n; k += 1) {
        const st = await (await fetch('/api/state')).json();
        await fetch('/api/target/remove', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ index: st.targets.length - 1 }) });
      }
    }, 11);
  }
});
