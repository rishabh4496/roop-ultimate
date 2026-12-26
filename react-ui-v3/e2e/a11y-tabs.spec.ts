// Axe-core accessibility audit for inner tabs and populated states on both chassis.
import AxeBuilder from '@axe-core/playwright';
import { expect, PNG_1X1, test } from './fixtures';
import { NAMES } from './names';

async function severeViolations(page: import('@playwright/test').Page): Promise<string[]> {
  const { violations } = await new AxeBuilder({ page }).analyze();
  return violations
    .filter((v) => v.impact === 'serious' || v.impact === 'critical')
    .map((v) => `${v.id} (${v.impact}): ${v.nodes.map((n) => n.target.join(',')).join(' | ')}`);
}

async function dismissAutoConsent(page: import('@playwright/test').Page): Promise<void> {
  for (let i = 0; i < 3; i += 1) {
    const dlg = page.locator('dialog[open][role="alertdialog"]').last();
    if (await dlg.isVisible().catch(() => false)) {
      const cancel = dlg.getByTestId('two-step-cancel');
      if (await cancel.isVisible().catch(() => false)) {
        await cancel.click({ timeout: 2000 }).catch(() => undefined);
      } else {
        await page.keyboard.press('Escape');
      }
      await page.waitForTimeout(200);
    } else {
      break;
    }
  }
}

async function setChassis(page: import('@playwright/test').Page, chassis: 'carbon' | 'surround'): Promise<void> {
  await page.evaluate((value) => {
    document.documentElement.dataset.chassis = value;
  }, chassis);
  await page.waitForTimeout(80);
}

for (const chassis of ['carbon', 'surround'] as const) {
  test(`Editor inner tabs pass axe (${chassis})`, async ({ page }) => {
    await page.route((u) => u.pathname === '/api/extras/frame_ops', (r) =>
      r.fulfill({ json: { upscale: ['esrganx2', 'span_x4'], colorize: ['deoldify_stable'], filter: ['pencil'] } }),
    );
    await page.goto('#/editor', { waitUntil: 'domcontentloaded' });
    await setChassis(page, chassis);
    await dismissAutoConsent(page);

    for (const tabName of ['Compare', 'Review', 'Recovery', 'NLE', 'File tools']) {
      await page.getByRole('tab', { name: tabName }).click();
      await page.waitForTimeout(200);
      expect.soft(await severeViolations(page), `${chassis}/editor/${tabName}`).toEqual([]);
    }

    await page.getByLabel('Choose a video or picture').setInputFiles({ name: 'holiday.png', mimeType: 'image/png', buffer: PNG_1X1 });
    await page.getByLabel('Size', { exact: true }).selectOption('1280x');
    await page.getByRole('button', { name: 'Make the new file' }).click();
    await expect(page.getByTestId('tool-result')).toBeVisible();
    expect.soft(await severeViolations(page), `${chassis}/editor/file-tools-result`).toEqual([]);
  });

  test(`Face Manager inner tabs pass axe (${chassis})`, async ({ page }) => {
    await page.goto('#/faces', { waitUntil: 'domcontentloaded' });
    await setChassis(page, chassis);
    await dismissAutoConsent(page);

    for (const btnName of ['People and angles', 'Face pairs', 'Faceset builder', 'Blend identities']) {
      await page.getByRole('button', { name: btnName }).click();
      await page.waitForTimeout(200);
      expect.soft(await severeViolations(page), `${chassis}/faces/${btnName}`).toEqual([]);
    }

    await page.getByRole('checkbox', { name: /Alice/ }).check();
    await page.getByRole('checkbox', { name: /Bob/ }).check();
    await expect(page.getByRole('meter', { name: 'Alice' })).toBeVisible();
    expect.soft(await severeViolations(page), `${chassis}/faces/blend-populated`).toEqual([]);
  });

  test(`Face Manager populated builder passes axe (${chassis})`, async ({ page }) => {
    test.fail(true, 'FaceManager.tsx:203 buttons visible text "−1"/"+1" does not match aria-label "Previous frame"/"Next frame" (label-content-name-mismatch)');
    await page.goto('#/faces', { waitUntil: 'domcontentloaded' });
    await setChassis(page, chassis);
    await dismissAutoConsent(page);

    await page.getByRole('button', { name: 'Faceset builder' }).click();
    const dlg = page.locator('dialog[open][role="alertdialog"]').last();
    await page.getByLabel('Add face images or a clip').setInputFiles({ name: 'walk.mp4', mimeType: 'video/mp4', buffer: PNG_1X1 });
    await dlg.waitFor({ state: 'visible', timeout: 2000 });
    await dlg.getByRole('button', { name: NAMES.twoStepConfirmButton }).click();
    await page.getByRole('button', { name: 'Cut faces from frame' }).waitFor({ state: 'visible' });
    await page.waitForTimeout(200);
    expect(await severeViolations(page), `${chassis}/faces/builder-populated`).toEqual([]);
  });

  test(`Models inner tabs pass axe (${chassis})`, async ({ page }) => {
    await page.goto('#/models', { waitUntil: 'domcontentloaded' });
    await setChassis(page, chassis);
    await dismissAutoConsent(page);

    for (const tabName of ['Inventory', 'Readiness', 'Files', 'Provider and engines']) {
      await page.getByRole('tab', { name: tabName }).click();
      await page.waitForTimeout(200);
      expect.soft(await severeViolations(page), `${chassis}/models/${tabName}`).toEqual([]);
    }
  });

  test(`Settings inner tabs pass axe (${chassis})`, async ({ page }) => {
    await page.route((u) => u.pathname === '/api/runtime/state', (r) =>
      r.fulfill({
        json: {
          sections: {
            PROVIDER: { status: 'ok', values: { active: 'CUDAExecutionProvider' } },
            ERRORS: { status: 'ok', values: { count: 0 } },
          },
        },
      }),
    );
    await page.goto('#/settings', { waitUntil: 'domcontentloaded' });
    await setChassis(page, chassis);
    await dismissAutoConsent(page);

    for (const tabName of ['Configuration', 'Machine', 'Storage', 'Motion and appearance']) {
      await page.getByRole('tab', { name: tabName }).click();
      await page.waitForTimeout(200);
      expect.soft(await severeViolations(page), `${chassis}/settings/${tabName}`).toEqual([]);
    }

    await page.getByRole('tab', { name: 'Machine' }).click();
    await page.getByRole('button', { name: 'Provider', exact: true }).click();
    await page.waitForTimeout(150);
    expect.soft(await severeViolations(page), `${chassis}/settings/machine-report`).toEqual([]);
  });

  test(`Settings scanned storage table passes axe (${chassis})`, async ({ page }) => {
    test.fail(true, 'Settings.tsx:161-162 role="table" rows lack role="columnheader"/role="cell" children (aria-required-children)');
    await page.goto('#/settings', { waitUntil: 'domcontentloaded' });
    await setChassis(page, chassis);
    await dismissAutoConsent(page);

    await page.getByRole('tab', { name: 'Storage' }).click();
    await page.getByRole('button', { name: 'Scan storage' }).click();
    await expect(page.getByRole('table', { name: 'Storage items' })).toBeVisible();
    await page.waitForTimeout(200);
    expect(await severeViolations(page), `${chassis}/settings/storage-scanned`).toEqual([]);
  });

  test(`Studio inspector inner tabs pass axe (${chassis})`, async ({ page }) => {
    await page.goto('#/studio', { waitUntil: 'domcontentloaded' });
    await setChassis(page, chassis);
    await page.waitForTimeout(500);
    await dismissAutoConsent(page);

    for (const tabName of ['Set up', 'Clip', 'Fine-tune', 'Render']) {
      await dismissAutoConsent(page);
      await page.getByRole('tab', { name: tabName }).click();
      await page.waitForTimeout(200);
      expect.soft(await severeViolations(page), `${chassis}/studio/${tabName}`).toEqual([]);
    }
  });
}
