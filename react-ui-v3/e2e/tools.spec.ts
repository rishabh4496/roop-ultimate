// The workflows UI 2.0 had and the first UI 3.0 did not: file tools, faceset directions, identity blending, the engine report.
import { test, expect, PNG_1X1 } from './fixtures';
import { NAMES } from './names';

const png = (name: string) => ({ name, mimeType: 'image/png', buffer: PNG_1X1 });

test('Editor: a file tool sends its form and shows the result beside the original', async ({ page, v3 }) => {
  await page.route((u) => u.pathname === '/api/extras/frame_ops', (r) => r.fulfill({ json: { upscale: ['esrganx2', 'span_x4'], colorize: ['deoldify_stable'], filter: ['pencil'] } }));
  await page.route((u) => u.pathname.startsWith('/outputs/'), (r) => r.fulfill({ contentType: 'image/png', body: PNG_1X1 }));
  await page.goto('#/editor', { waitUntil: 'domcontentloaded' });
  await page.getByRole('tab', { name: 'File tools' }).click();
  await page.getByLabel('Choose a video or picture').setInputFiles(png('holiday.png'));
  await page.getByLabel('Size', { exact: true }).selectOption('1280x');
  const sent = page.waitForRequest((r) => r.url().endsWith('/api/extras/apply'));
  await page.getByRole('button', { name: 'Make the new file' }).click();
  expect((await sent).postData()).toMatch(/name="resolution"\r\n\r\n1280x/);
  await expect(page.getByTestId('tool-result').getByAltText('Result')).toBeVisible();
  await expect(page.getByTestId('tool-result').getByAltText('Original')).toBeVisible();

  await page.getByText('Make larger', { exact: true }).click();
  await page.getByLabel('Model', { exact: true }).selectOption('span_x4');
  const enhance = page.waitForRequest((r) => r.url().endsWith('/api/extras/enhance'));
  await page.getByRole('button', { name: 'Make larger now' }).click();
  const form = (await enhance).postData();
  expect(form).toMatch(/name="operation"\r\n\r\nupscale/);
  expect(form).toMatch(/name="subtype"\r\n\r\nspan_x4/);
  await expect(page.getByTestId('tool-result')).toContainText('upscale_span_x4');
  expect(v3.errors).toEqual([]);
});

test('Face Manager: directions, tidy-up, and the clip stays after a cut', async ({ page, v3 }) => {
  await page.goto('#/faces', { waitUntil: 'domcontentloaded' });
  await page.getByRole('tab', { name: 'Faceset builder' }).click();
  const yes = async () => {
    const dialog = page.getByRole('alertdialog').last();
    const confirm = dialog.getByRole('button', { name: NAMES.twoStepConfirmButton });
    await expect(dialog).toBeVisible();
    await expect(confirm).toBeEnabled();
    await confirm.click();
    await expect(dialog).toBeHidden();
  };
  await page.getByLabel('Add face images or a clip').setInputFiles({ name: 'walk.mp4', mimeType: 'video/mp4', buffer: PNG_1X1 });
  await yes();
  const cut = page.getByRole('button', { name: 'Cut faces from frame' });
  for (let faces = 1; faces <= 6; faces += 1) {
    await cut.click();
    await yes();
    await expect(page.getByAltText(`Builder face ${faces}`)).toBeVisible();
  }
  await expect(page.getByRole('button', { name: /^Show face \d+/ })).toHaveCount(6);
  await page.getByRole('button', { name: /^Show face 3/ }).click();
  await expect(page.locator('.fm-builder-face').nth(2).locator('[data-face-select]')).toBeFocused();
  // Another tab and back: the engine still has the faces, so the screen must too.
  await page.getByRole('tab', { name: 'Face pairs' }).click();
  await page.getByRole('tab', { name: 'Faceset builder' }).click();
  await expect(page.getByAltText('Builder face 6')).toBeVisible();
  await page.getByRole('button', { name: 'Remove blurry and repeated' }).click();
  const ask = page.getByRole('alertdialog', { name: /^Remove \d+ faces? from the builder/ });
  await expect(ask).toContainText('blurry');
  const remove = ask.getByRole('button', { name: 'Remove' });
  await expect(remove).toBeEnabled();
  await remove.click();
  await expect(ask).toBeHidden();
  await expect(page.getByAltText('Builder face 6')).toHaveCount(0);
  await expect(cut).toBeVisible();
  expect(v3.errors).toEqual([]);
});

test('Face Manager: a blend is measured, then saved only after authorization', async ({ page, v3 }) => {
  await page.goto('#/faces', { waitUntil: 'domcontentloaded' });
  await page.getByRole('tab', { name: 'Blend identities' }).click();
  await page.getByRole('checkbox', { name: /Alice/ }).check();
  await page.getByRole('checkbox', { name: /Bob/ }).check();
  await expect(page.getByRole('meter', { name: 'Alice' })).toBeVisible();
  await page.getByLabel('Name of the new faceset').fill('Alice and Bob');
  await page.getByRole('button', { name: 'Save to the library' }).click();
  expect(v3.posted('/api/facemgr/morph/save')).toBe(false);
  const authorization = page.getByRole('alertdialog', { name: /authorize saving/i });
  const authorize = authorization.getByRole('button', { name: 'Authorize' });
  await expect(authorization).toBeVisible();
  await expect(authorize).toBeEnabled();
  await authorize.click();
  await expect(authorization).toBeHidden();
  await expect.poll(() => v3.posts.find((p) => p.path === '/api/facemgr/morph/save')?.body).toMatchObject({ name: 'Alice and Bob', consent_attested: true, components: [{ id: 'lib:Alice.fsz', weight: 1 }, { id: 'lib:Bob.fsz', weight: 1 }] });
  await expect(page.getByRole('checkbox', { name: /Alice and Bob/ })).toBeVisible();
  expect(v3.errors).toEqual([]);
});

test('Settings: the engine report lists every section as sent', async ({ page, v3 }) => {
  await page.route((u) => u.pathname === '/api/runtime/state', (r) => r.fulfill({ json: { sections: { PROVIDER: { status: 'ok', values: { active: 'CUDAExecutionProvider' } }, ERRORS: { status: 'ok', values: { count: 0 } } } } }));
  await page.goto('#/settings', { waitUntil: 'domcontentloaded' });
  await page.getByRole('tab', { name: 'Machine' }).click();
  await page.getByRole('button', { name: 'Provider', exact: true }).click();
  await expect(page.getByText('CUDAExecutionProvider')).toBeVisible();
  expect(v3.errors).toEqual([]);
});
