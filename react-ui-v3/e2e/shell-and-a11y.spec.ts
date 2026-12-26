// Shell, terms gate, navigation (Alt+1..Alt+0 and click), axe-core on both chassis,
// Studio no-scroll check at 1280x720 / 1440x900 / 1920x1080, and previews into docs/v3-previews/.
import { mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import AxeBuilder from '@axe-core/playwright';
import { expect, test } from './fixtures';
import { HOST_TEST_IDS, NAMES, PAGE_BUTTONS } from './names';

const here = dirname(fileURLToPath(import.meta.url));
const PREVIEWS_DIR = resolve(here, '../../docs/v3-previews');
const STUDIO_SIZES = [
  { width: 1280, height: 720 },
  { width: 1440, height: 900 },
  { width: 1920, height: 1080 },
] as const;

test('terms gate blocks a fresh install until accepted and stays accepted on reload', async ({ page, v3 }) => {
  let accepted = false;
  await page.route((u) => u.pathname === '/api/terms', (route) =>
    route.fulfill({
      json: {
        text: 'Use Roop Ultimate only on material you have the right to use.',
        version: 'v3-e2e-1',
        acknowledged: accepted,
      },
    }),
  );
  await page.route((u) => u.pathname === '/api/terms/acknowledge', (route) => {
    accepted = true;
    return route.fulfill({ json: { acknowledged: true, version: 'v3-e2e-1' } });
  });

  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  const dialog = page.getByRole('dialog', { name: NAMES.termsDialog });
  await expect(dialog).toBeVisible();
  const acceptBtn = dialog.getByRole('button', { name: NAMES.termsAcceptButton });
  await expect(acceptBtn).toBeDisabled();
  await dialog.getByRole('checkbox', { name: NAMES.termsCheckbox }).check();
  await expect(acceptBtn).toBeEnabled();
  await acceptBtn.click();
  await expect(dialog).toBeHidden();
  expect(v3.posted('/api/terms/acknowledge')).toBe(true);
  await expect(page.getByRole('link', { name: 'Studio', exact: true })).toBeVisible();

  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(page.getByRole('link', { name: 'Studio', exact: true })).toBeVisible();
  await expect(dialog).toHaveCount(0);
});

async function dismissAutoConsent(page: import('@playwright/test').Page): Promise<void> {
  const cancel = page.getByTestId('two-step-cancel');
  if (await cancel.waitFor({ state: 'visible', timeout: 1500 }).then(() => true, () => false)) {
    await cancel.click();
    await expect(cancel).toBeHidden();
  }
}

test('all ten pages are reachable by click and by Alt+1..Alt+0', async ({ page }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await dismissAutoConsent(page);
  for (const p of PAGE_BUTTONS) {
    const link = page.getByRole('link', { name: p.name, exact: true });
    await expect(link).toBeVisible();
    await link.click();
    await expect(page).toHaveURL(new RegExp(`#/${p.route}(?:$|[/?])`));
  }
  for (const p of PAGE_BUTTONS) {
    await page.keyboard.press(`Alt+${p.key}`);
    await expect(page).toHaveURL(new RegExp(`#/${p.route}(?:$|[/?])`));
  }
});

for (const chassis of ['carbon', 'surround'] as const) {
  test(`axe-core finds no serious or critical violations on all ten pages (${chassis} chassis)`, async ({ page }) => {
    mkdirSync(PREVIEWS_DIR, { recursive: true });
    await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
    await page.evaluate((value) => {
      document.documentElement.dataset.chassis = value;
    }, chassis);
    await dismissAutoConsent(page);

    for (const p of PAGE_BUTTONS) {
      await page.getByRole('link', { name: p.name, exact: true }).click();
      await page.waitForTimeout(350);
      await dismissAutoConsent(page);
      const { violations } = await new AxeBuilder({ page }).analyze();
      const severe = violations
        .filter((v) => v.impact === 'serious' || v.impact === 'critical')
        .map((v) => `${v.id} (${v.impact}): ${v.nodes.map((n) => n.target.join(',')).join(' | ')}`);
      expect.soft(severe, `${chassis}/${p.route}`).toEqual([]);
      await page.screenshot({
        path: resolve(PREVIEWS_DIR, `${chassis}-${p.route}.png`),
        animations: 'disabled',
      });
    }
  });
}

test('Studio has no page scroll at 1280x720, 1440x900, and 1920x1080', async ({ page }) => {
  await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
  await expect(page.getByTestId(HOST_TEST_IDS.viewport)).toBeVisible();
  for (const size of STUDIO_SIZES) {
    await page.setViewportSize(size);
    await page.waitForTimeout(250);
    const overflow = await page.evaluate(() => ({
      scrollHeight: document.documentElement.scrollHeight,
      clientHeight: document.documentElement.clientHeight,
      scrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth,
    }));
    expect.soft(
      overflow.scrollHeight <= overflow.clientHeight + 1,
      `vertical overflow at ${size.width}x${size.height}: ${JSON.stringify(overflow)}`,
    ).toBe(true);
    expect.soft(
      overflow.scrollWidth <= overflow.clientWidth + 1,
      `horizontal overflow at ${size.width}x${size.height}: ${JSON.stringify(overflow)}`,
    ).toBe(true);
  }
});
