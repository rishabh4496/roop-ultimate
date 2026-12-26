// Gate: Contract A (transientStore). Scrubbing the timeline, panning/zooming the viewport,
// and pushing telemetry must cause 0 additional React renders for:
//   TimelineCanvas, StudioViewportHost, RotoCanvas, TelemetryHudCanvas
// AND their canvas pixels must actually change (so the check cannot pass by doing nothing).
//
// Usage: node .render-check/render-transient-viewport.mjs [--url <http://...>]
import process from 'node:process';
import { attachPageErrorCollector, launchChromium, startMockAndPreview } from './helpers.mjs';

const HOSTS = ['TimelineCanvas', 'StudioViewportHost', 'RotoCanvas', 'TelemetryHudCanvas'];

function parseUrlArg(argv) {
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--url' && argv[i + 1]) return argv[++i];
  }
  return null;
}

async function hostCanvasBox(page, testId) {
  const host = page.getByTestId(testId);
  await host.waitFor({ state: 'visible', timeout: 15_000 });
  const canvas = host.locator('canvas').first();
  const target = (await canvas.count()) > 0 ? canvas : host;
  const box = await target.boundingBox();
  if (!box || box.width < 4 || box.height < 4) {
    throw new Error(`${testId} has no visible drawable area (${JSON.stringify(box)})`);
  }
  return { target, box };
}

async function snapshotBytes(target) {
  return target.screenshot({ animations: 'disabled' });
}

const explicitUrl = parseUrlArg(process.argv.slice(2));
const servers = explicitUrl ? null : await startMockAndPreview();
const baseUrl = explicitUrl || servers.previewUrl;
let browser;

try {
  browser = await launchChromium();
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  const errors = attachPageErrorCollector(page);

  await page.addInitScript(() => {
    window.__ROOP_RENDERS__ = {};
  });

  // Track chunk requests so we also confirm three-3d is not requested during Studio boot.
  const threeRequests = [];
  page.on('request', (req) => {
    if (/\/assets\/three-3d(?:[-.].+)?\.js(?:\?|$)/i.test(req.url())) {
      threeRequests.push(req.url());
    }
  });

  // Push deterministic telemetry over /ws/telemetry so TelemetryHudCanvas receives live samples.
  let wsSend = null;
  await page.routeWebSocket(/\/ws\/telemetry/, (ws) => {
    wsSend = (payload) => {
      try {
        ws.send(JSON.stringify(payload));
      } catch {
        // Socket may already be closed during teardown.
      }
    };
    wsSend({ event: 'hello', processing: false, fps: 0, progress: 0, done: 0, total: 0 });
  });

  await page.goto(`${baseUrl}#/studio`, { waitUntil: 'domcontentloaded' });

  // Dismiss the auto-opened preview consent dialog if the seeded mock clip triggered it.
  const cancelConsent = page.getByTestId('two-step-cancel');
  if (await cancelConsent.waitFor({ state: 'visible', timeout: 1500 }).then(() => true, () => false)) {
    await cancelConsent.click();
    await cancelConsent.waitFor({ state: 'hidden', timeout: 5000 });
  }

  // Mount RotoCanvas (roto tool) and TelemetryHudCanvas (Terminal dock) alongside StudioViewportHost and TimelineCanvas.
  await page.getByRole('button', { name: 'Roto', exact: true }).click();
  await page.getByRole('button', { name: /Terminal/i }).click();

  // Wait for every transient host to be mounted and visible with a non-empty box.
  const targets = {};
  for (const name of HOSTS) {
    targets[name] = await hostCanvasBox(page, name);
  }
  // Allow initial mount + first draw frame to settle before taking the baseline.
  await page.waitForTimeout(400);

  const baselineRenders = await page.evaluate((names) => {
    const counts = window.__ROOP_RENDERS__ || {};
    return Object.fromEntries(names.map((n) => [n, counts[n] ?? 0]));
  }, HOSTS);

  const beforePng = {};
  for (const name of HOSTS) {
    beforePng[name] = await snapshotBytes(targets[name].target);
  }

  // 1) 120 real pointer moves over TimelineCanvas (pointer down + sweep; measure 0 renders during moves).
  const tl = targets.TimelineCanvas.box;
  await page.mouse.move(tl.x + 8, tl.y + tl.height * 0.5);
  await page.mouse.down();
  await page.waitForTimeout(50);
  const tlBeforeMoves = await page.evaluate(() => (window.__ROOP_RENDERS__ || {}).TimelineCanvas ?? 0);
  for (let i = 1; i <= 120; i += 1) {
    const t = i / 120;
    const x = tl.x + 8 + t * (tl.width - 16);
    const y = tl.y + tl.height * (0.4 + 0.2 * Math.sin(t * Math.PI * 2));
    await page.mouse.move(x, y);
  }
  const tlAfterMoves = await page.evaluate(() => (window.__ROOP_RENDERS__ || {}).TimelineCanvas ?? 0);
  await page.mouse.up();
  await page.waitForTimeout(50);

  // 2) 120 real pointer moves over StudioViewportHost (pan drag + zoom wheel + pointer sweep).
  // Use the viewport toolbar-free edge or middle-drag so RotoCanvas does not swallow panning.
  const vp = targets.StudioViewportHost.box;
  await page.mouse.move(vp.x + vp.width * 0.3, vp.y + vp.height * 0.3);
  await page.mouse.wheel(0, -180);
  await page.mouse.down({ button: 'middle' });
  const vpBeforeMoves = await page.evaluate(() => (window.__ROOP_RENDERS__ || {}).StudioViewportHost ?? 0);
  for (let i = 1; i <= 120; i += 1) {
    const t = i / 120;
    const x = vp.x + vp.width * (0.2 + 0.6 * t);
    const y = vp.y + vp.height * (0.2 + 0.6 * Math.abs(Math.sin(t * Math.PI * 3)));
    await page.mouse.move(x, y);
  }
  const vpAfterMoves = await page.evaluate(() => (window.__ROOP_RENDERS__ || {}).StudioViewportHost ?? 0);
  await page.mouse.up({ button: 'middle' });

  // 3) 120 real pointer moves dragging a roto draft point across RotoCanvas (0 renders before commit on pointerup).
  const rc = targets.RotoCanvas.box;
  await page.mouse.move(rc.x + rc.width * 0.35, rc.y + rc.height * 0.35);
  await page.mouse.down();
  const rcBefore = await page.evaluate(() => (window.__ROOP_RENDERS__ || {}).RotoCanvas ?? 0);
  for (let i = 1; i <= 120; i += 1) {
    const t = i / 120;
    await page.mouse.move(rc.x + rc.width * (0.35 + t * 0.2), rc.y + rc.height * (0.35 + Math.sin(t * Math.PI) * 0.15));
  }
  const rcAfter = await page.evaluate(() => (window.__ROOP_RENDERS__ || {}).RotoCanvas ?? 0);
  await page.mouse.up();

  // 4) 120 telemetry pushes across the WebSocket.
  const telBefore = await page.evaluate(() => (window.__ROOP_RENDERS__ || {}).TelemetryHudCanvas ?? 0);
  for (let i = 1; i <= 120; i += 1) {
    if (wsSend) {
      wsSend({
        event: 'progress',
        processing: false,
        fps: 12 + (i % 45) * 0.9,
        fps_now: 12 + (i % 45) * 0.9,
        dashboard: { active: true, system: { gpu_util_pct: 30 + (i % 65), gpu_mem_used_gb: 3.2 + (i % 40) * 0.12 } },
      });
    }
    await page.waitForTimeout(8);
  }
  await page.waitForTimeout(200);
  const telAfter = await page.evaluate(() => (window.__ROOP_RENDERS__ || {}).TelemetryHudCanvas ?? 0);

  const afterRenders = await page.evaluate((names) => {
    const counts = window.__ROOP_RENDERS__ || {};
    return Object.fromEntries(names.map((n) => [n, counts[n] ?? 0]));
  }, HOSTS);

  const afterPng = {};
  for (const name of HOSTS) {
    afterPng[name] = await snapshotBytes(targets[name].target);
  }

  // 5) 120 real pointer moves dragging the line of the before/after view.
  await page.getByRole('button', { name: 'Compare', exact: true }).click();
  const wipe = page.locator('.viewport__wipe');
  const wipeBox = await wipe.boundingBox();
  const surfaceRenders = () => page.evaluate(() => (window.__ROOP_RENDERS__ || {}).ViewportSurface ?? 0);
  await page.mouse.move(wipeBox.x + wipeBox.width / 2, wipeBox.y + wipeBox.height / 3);
  await page.mouse.down();
  await page.waitForTimeout(300);
  const wipeBefore = await surfaceRenders();
  for (let i = 1; i <= 120; i += 1) await page.mouse.move(wipeBox.x + wipeBox.width / 2 - i, wipeBox.y + wipeBox.height / 3);
  const wipeAfter = await surfaceRenders();
  await page.mouse.up();
  const wipeMoved = wipeBox.x - (await wipe.boundingBox()).x;

  const failures = [];
  if (!wipeBefore || wipeAfter !== wipeBefore) failures.push(`ViewportSurface: expected 0 additional React renders while the wipe moves, got ${wipeAfter - wipeBefore} (of ${wipeBefore} so far)`);
  if (Math.abs(wipeMoved - 120) > 3) failures.push(`the wipe line followed the pointer by ${wipeMoved}px instead of 120px`);
  const deltas = {
    TimelineCanvas: tlAfterMoves - tlBeforeMoves,
    StudioViewportHost: Math.max(vpAfterMoves - vpBeforeMoves, afterRenders.StudioViewportHost - baselineRenders.StudioViewportHost),
    RotoCanvas: rcAfter - rcBefore,
    TelemetryHudCanvas: Math.max(telAfter - telBefore, afterRenders.TelemetryHudCanvas - baselineRenders.TelemetryHudCanvas),
  };
  for (const name of HOSTS) {
    const delta = deltas[name];
    if (delta !== 0) {
      failures.push(`${name}: expected 0 additional React renders during 120 ticks, got +${delta}`);
    }
    const changed = !beforePng[name].equals(afterPng[name]);
    if (!changed) {
      failures.push(`${name}: canvas pixels did not change during interaction (host may not be drawing)`);
    }
  }
  if (threeRequests.length > 0) {
    failures.push(`three-3d chunk must not load during Studio boot, got: ${threeRequests.join(', ')}`);
  }
  if (errors.length > 0) {
    failures.push(`Page errors:\n  ${errors.join('\n  ')}`);
  }

  if (failures.length > 0) {
    console.error('FAIL render-transient-viewport:');
    for (const f of failures) console.error(`  ${f}`);
    process.exitCode = 1;
  } else {
    console.log('PASS render-transient-viewport: 120 ticks, 0 extra renders, pixel changes verified, and 0 three-3d boot requests for', HOSTS.join(', '));
  }
} finally {
  if (browser) await browser.close();
  if (servers) servers.stop();
}
