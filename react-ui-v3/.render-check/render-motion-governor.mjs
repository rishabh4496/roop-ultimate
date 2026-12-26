// Gate: Contract E (motionGovernor). Decorative 3D loops run only through governedLoop():
//   - window.__ROOP_3D_TICKS__ grows while idle with KineticStage3D visible
//   - 0 ticks for 1 s while a render is active (pushed via /ws/telemetry)
//   - 0 ticks for 1 s while prefers-reduced-motion: reduce is active
//   - 0 ticks for 1 s while document.hidden is true
//
// Usage: node .render-check/render-motion-governor.mjs [--url <http://...>]
import process from 'node:process';
import { attachPageErrorCollector, launchChromium, startMockAndPreview } from './helpers.mjs';

function parseUrlArg(argv) {
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === '--url' && argv[i + 1]) return argv[++i];
  }
  return null;
}

const explicitUrl = parseUrlArg(process.argv.slice(2));
const servers = explicitUrl ? null : await startMockAndPreview();
const baseUrl = explicitUrl || servers.previewUrl;
let browser;

async function readTicks(page) {
  return page.evaluate(() => Number(window.__ROOP_3D_TICKS__ ?? -1));
}

try {
  browser = await launchChromium();
  const context = await browser.newContext({
    viewport: { width: 1440, height: 900 },
    reducedMotion: 'no-preference',
  });
  const page = await context.newPage();
  const errors = attachPageErrorCollector(page);

  await page.addInitScript(() => {
    window.__ROOP_3D_TICKS__ = 0;
  });

  let wsSend = null;
  let renderProcessing = false;
  await page.route((u) => u.pathname === '/api/progress', async (route) => {
    const res = await route.fetch();
    const json = await res.json();
    await route.fulfill({ response: res, json: { ...json, processing: renderProcessing } });
  });
  await page.routeWebSocket(/\/ws\/telemetry/, (ws) => {
    wsSend = (payload) => {
      if (typeof payload?.processing === 'boolean') renderProcessing = payload.processing;
      try {
        ws.send(JSON.stringify(payload));
      } catch {
        // Socket may already be closed during teardown.
      }
    };
    wsSend({ event: 'hello', processing: false });
  });

  // Track three-3d chunk requests to prove Contract F at runtime (0 on initial boot, loaded on hover).
  const threeRequests = [];
  page.on('request', (req) => {
    if (/\/assets\/three-3d(?:[-.].+)?\.js(?:\?|$)/i.test(req.url())) {
      threeRequests.push(req.url());
    }
  });

  // Serve an empty Studio state so the cold-start guide (.st-guide) renders, then hover to lazy-mount KineticStage3D.
  await page.route((u) => u.pathname === '/api/state', (route) =>
    route.fulfill({ json: { sources: [], sources_info: [], targets: [], selected_target: 0, target_person_ids: [], face_mapping: {} } }),
  );
  await page.goto(`${baseUrl}#/studio`, { waitUntil: 'domcontentloaded' });
  const guide = page.locator('.st-guide');
  await guide.waitFor({ state: 'visible', timeout: 15_000 });
  await page.waitForTimeout(300);
  const failures = [];
  if (threeRequests.length !== 0) {
    failures.push(`three-3d lazy boot: expected 0 requests before hovering .st-guide, got ${threeRequests.length} (${threeRequests.join(', ')})`);
  }
  await guide.hover();
  await page.getByTestId('KineticStage3D').waitFor({ state: 'visible', timeout: 15_000 });
  if (threeRequests.length === 0) {
    failures.push('three-3d lazy load: expected three-3d chunk to load after hovering .st-guide, got 0 requests');
  }

  // 1) Idle + visible: ticks must grow.
  const idleStart = await readTicks(page);
  await page.waitForTimeout(800);
  const idleEnd = await readTicks(page);
  if (idleStart < 0 || idleEnd <= idleStart) {
    failures.push(`idle: expected __ROOP_3D_TICKS__ to grow while KineticStage3D is visible (${idleStart} -> ${idleEnd})`);
  }

  // 2) Render active: push processing=true over telemetry WS; 0 ticks for 1 s.
  if (wsSend) {
    wsSend({ event: 'progress', processing: true, progress: 0.25, done: 10, total: 40 });
  }
  await page.waitForTimeout(200);
  const activeStart = await readTicks(page);
  await page.waitForTimeout(1050);
  const activeEnd = await readTicks(page);
  if (activeEnd !== activeStart) {
    failures.push(`renderActive: expected 0 ticks over 1 s while rendering, got +${activeEnd - activeStart} (${activeStart} -> ${activeEnd})`);
  }
  if (wsSend) {
    wsSend({ event: 'progress', processing: false, progress: 1, done: 40, total: 40 });
  }
  await page.waitForTimeout(200);
  // Guide unmounts while processing=true and remounts with near=false; move off and re-enter so onPointerEnter fires.
  await guide.waitFor({ state: 'visible', timeout: 5_000 });
  await page.mouse.move(0, 0);
  await guide.hover();
  await page.getByTestId('KineticStage3D').waitFor({ state: 'visible', timeout: 5_000 });

  // 3) Reduced motion: 0 ticks for 1 s.
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.waitForTimeout(200);
  const reducedStart = await readTicks(page);
  await page.waitForTimeout(1050);
  const reducedEnd = await readTicks(page);
  if (reducedEnd !== reducedStart) {
    failures.push(`reducedMotion: expected 0 ticks over 1 s under reduced motion, got +${reducedEnd - reducedStart} (${reducedStart} -> ${reducedEnd})`);
  }
  await page.emulateMedia({ reducedMotion: 'no-preference' });
  await page.waitForTimeout(200);

  // Confirm ticks resume before testing hidden, so hidden cannot pass on a stuck governor.
  const resumedStart = await readTicks(page);
  await page.waitForTimeout(500);
  const resumedEnd = await readTicks(page);
  if (resumedEnd <= resumedStart) {
    failures.push(`resume: expected ticks to resume after clearing reducedMotion (${resumedStart} -> ${resumedEnd})`);
  }

  // 4) Hidden document: 0 ticks for 1 s.
  await page.evaluate(() => {
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => true });
    document.dispatchEvent(new Event('visibilitychange'));
  });
  await page.waitForTimeout(200);
  const hiddenStart = await readTicks(page);
  await page.waitForTimeout(1050);
  const hiddenEnd = await readTicks(page);
  if (hiddenEnd !== hiddenStart) {
    failures.push(`hidden: expected 0 ticks over 1 s while tab is hidden, got +${hiddenEnd - hiddenStart} (${hiddenStart} -> ${hiddenEnd})`);
  }

  if (errors.length > 0) {
    failures.push(`Page errors:\n  ${errors.join('\n  ')}`);
  }

  if (failures.length > 0) {
    console.error('FAIL render-motion-governor:');
    for (const f of failures) console.error(`  ${f}`);
    process.exitCode = 1;
  } else {
    console.log(
      `PASS render-motion-governor: three-3d boot 0 -> hover ${threeRequests.length}, idle +${idleEnd - idleStart}, renderActive +0, reducedMotion +0, resume +${resumedEnd - resumedStart}, hidden +0`,
    );
  }
} finally {
  if (browser) await browser.close();
  if (servers) servers.stop();
}
