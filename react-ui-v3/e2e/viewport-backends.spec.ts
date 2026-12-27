// The studio picture on each graphics path. Every other spec draws whatever the test browser happens to offer,
// which hid a preview that was black on every real graphics card.
import type { Page } from '@playwright/test';
import { expect, test } from './fixtures';

const PICTURE = '<svg xmlns="http://www.w3.org/2000/svg" width="640" height="360">'
  + '<rect width="320" height="180" fill="#f00"/><rect x="320" width="320" height="180" fill="#0f0"/>'
  + '<rect y="180" width="320" height="180" fill="#00f"/><rect x="320" y="180" width="320" height="180" fill="#ff0"/></svg>';

// A software WebGPU adapter, so a machine without a graphics card (CI) runs this path too. With fewer flags the
// Linux test browser loses the device, and even a page that only clears a WebGPU canvas to red stays black.
test.use({ launchOptions: { args: ['--enable-unsafe-webgpu', '--use-webgpu-adapter=swiftshader', '--use-angle=swiftshader',
  '--enable-unsafe-swiftshader', '--enable-features=Vulkan', '--use-vulkan=swiftshader'] } });

async function openPicture(page: Page) {
  await page.route((url) => url.pathname === '/api/target/preview', (route) => route.fulfill({ contentType: 'image/svg+xml', body: PICTURE }));
  await page.goto('#/studio');
  const canvas = page.getByTestId('StudioViewportHost').locator('canvas.viewport__canvas');
  await expect(canvas).toBeVisible();
  // The preview's permission question covers the picture; it opens a moment after the page.
  await page.getByTestId('two-step-cancel').click();
  return canvas;
}

type Canvas = Awaited<ReturnType<typeof openPicture>>;

/** A canvas only hands out the kind of context it already has. */
const backendOf = (canvas: Canvas) => canvas.evaluate((node: HTMLCanvasElement) => ['webgpu', 'webgl2', '2d'].find((kind) => node.getContext(kind)));

/** Colours on the screen: the four quadrants, then the far left edge (a hole in the WebGL2 quad showed only there). */
async function colours(canvas: Canvas) {
  const shot = (await canvas.screenshot()).toString('base64');
  return canvas.evaluate(async (_node, data) => {
    const image = new Image();
    image.src = `data:image/png;base64,${data}`;
    await image.decode();
    const copy = document.createElement('canvas');
    copy.width = image.naturalWidth;
    copy.height = image.naturalHeight;
    const context = copy.getContext('2d')!;
    context.drawImage(image, 0, 0);
    return [[0.3, 0.3], [0.7, 0.3], [0.3, 0.7], [0.7, 0.7], [0.02, 0.45]].map(([x, y]) =>
      [...context.getImageData(Math.floor(x * copy.width), Math.floor(y * copy.height), 1, 1).data.slice(0, 3)].map((value) => (value > 127 ? 'f' : '0')).join(''));
  }, shot);
}

for (const backend of ['webgpu', 'webgl2'] as const) {
  test(`the studio picture is drawn with ${backend}`, async ({ page }) => {
    if (backend === 'webgl2') await page.addInitScript(() => { delete (Navigator.prototype as { gpu?: unknown }).gpu; });
    const canvas = await openPicture(page);
    if (backend === 'webgpu') {
      const adapter = await page.evaluate(async () => !!(await navigator.gpu?.requestAdapter()));
      test.skip(!adapter, 'this browser offers no WebGPU adapter');
    }
    await expect.poll(() => colours(canvas)).toEqual(['f00', '0f0', '00f', 'ff0', 'f00']);
    expect(await backendOf(canvas)).toBe(backend);
  });
}

test('a clip can be watched before a face photo is added', async ({ page }) => {
  await page.route((url) => url.pathname === '/api/target/preview', (route) => route.fulfill({ contentType: 'image/svg+xml', body: PICTURE }));
  await page.route((url) => url.pathname === '/api/state', async (route) => {
    const response = await route.fetch();
    await route.fulfill({ response, json: { ...await response.json(), source_faces: [], source_faces_info: [] } });
  });
  await page.goto('#/studio');
  await expect.poll(() => colours(page.getByTestId('StudioViewportHost').locator('canvas.viewport__canvas'))).toEqual(['f00', '0f0', '00f', 'ff0', 'f00']);
  await expect(page.getByText('One clear, front-facing photo')).toHaveCount(0);
});
