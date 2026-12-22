// The shell at every size and style: nothing covered or cut off, targets large enough, text readable as drawn,
// keyboard and high-contrast use, and no request that leaves this machine.
import { test, expect, SCREENS, openScreen } from './fixtures.js';
import { textContrast } from './contrast.js';
import AxeBuilder from '@axe-core/playwright';

// 640x360 is a 1280x720 window at 200% browser zoom.
const SIZES = [[360, 800], [640, 360], [768, 1024], [1280, 720], [1920, 1080]];

// Runs in the page: what a pointer cannot reach at this size, and targets under 24 px without room around them (WCAG 2.5.8).
function unreachable() {
  const main = document.getElementById('main');
  const name = (e) => `${e.tagName.toLowerCase()} "${(e.getAttribute('aria-label') || e.innerText || e.title || e.type || '').trim().slice(0, 40)}"`;
  const bad = [];
  document.querySelectorAll('html,body,#root').forEach((e) => { e.scrollTop = 0; });
  const top = document.querySelector('.topbar').getBoundingClientRect().top;
  if (top !== 0) bad.push(`the top bar starts ${top} px down the window`);
  if (document.documentElement.scrollWidth > innerWidth) bad.push('the page scrolls sideways');
  if (main.scrollWidth > main.clientWidth) bad.push(`the content is ${main.scrollWidth - main.clientWidth} px wider than its column`);
  const controls = [...document.querySelectorAll('button,a[href],input,select,textarea,[role=separator][tabindex],[role=slider]')]
    // A face tag sits on the picture, which moves under the viewport's own tools; the People panel offers the same choice.
    .filter((e) => !e.disabled && !e.closest('[inert],.sr-only,.face-tag') && e.checkVisibility({ opacityProperty: true, visibilityProperty: true })
      && getComputedStyle(e).pointerEvents !== 'none' && e.getBoundingClientRect().width > 0);
  for (const e of controls) {
    e.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' });
    const b = e.getBoundingClientRect();
    const [x, y] = [b.x + b.width / 2, b.y + b.height / 2];
    if (x < 0 || y < 0 || x > innerWidth || y > innerHeight) { bad.push(`${name(e)} is off screen`); continue; }
    const hit = document.elementFromPoint(x, y);
    if (hit && !e.contains(hit) && !hit.contains(e) && !e.closest('label')?.contains(hit)) bad.push(`${name(e)} is covered by ${name(hit)}`);
    // Splitters and the In / Out handles widen their grab area with a pseudo-element.
    if (Math.min(b.width, b.height) >= 23.5 || e.closest('label') || e.matches('[role=separator],[data-handle]')) continue;
    const crowd = controls.find((o) => {
      if (o === e || o.contains(e) || e.contains(o)) return false;
      const r = o.getBoundingClientRect();
      return Math.hypot(Math.max(r.x - x, 0, x - r.right), Math.max(r.y - y, 0, y - r.bottom)) < 12;
    });
    if (crowd) bad.push(`${name(e)} is ${Math.round(b.width)}x${Math.round(b.height)}, next to ${name(crowd)}`);
  }
  const [hud, view] = ['.pv-hud', '.pv-inspect'].map((q) => document.querySelector(q)?.getBoundingClientRect());
  if (hud && view && hud.right > view.left && view.right > hud.left && hud.bottom > view.top && view.bottom > hud.top) bad.push('the frame line and the view switch overlap');
  main.scrollTop = 0;
  return [...new Set(bad)];
}

for (const { route } of SCREENS) {
  test(`${route}: every control can be reached at every size, and axe finds nothing serious`, async ({ page }) => {
    await openScreen(page, route);
    for (const [width, height] of SIZES) {
      await page.setViewportSize({ width, height });
      await page.waitForTimeout(350);
      expect.soft(await page.evaluate(unreachable), `${width}x${height}`).toEqual([]);
    }
    await page.setViewportSize({ width: 1600, height: 960 });
    const { violations } = await new AxeBuilder({ page }).analyze();
    expect.soft(violations.filter((v) => ['serious', 'critical'].includes(v.impact)).map((v) => `${v.id}: ${v.nodes.map((n) => n.target).join(' ')}`)).toEqual([]);
  });
}

const readable = (list) => list.map((t) => `${t.ratio}:1 "${t.text}" (${t.fg} on ${t.bg})`);

test('text is readable as drawn on every screen', async ({ page }) => {
  for (const { route } of SCREENS) {
    await openScreen(page, route);
    for (let more = true, step = 0; more && step < 3; step += 1) {
      expect.soft(readable(await textContrast(page)), `${route}, part ${step + 1}`).toEqual([]);
      more = await page.evaluate(() => { const m = document.getElementById('main'); const y = m.scrollTop; m.scrollTop += 700; return m.scrollTop > y + 20; });
      await page.waitForTimeout(150);
    }
  }
});

test('text is readable as drawn in every style and palette', async ({ page }) => {
  await openScreen(page);
  const look = (key, value) => page.evaluate(([k, v]) => { document.documentElement.dataset[k] = v; }, [key, value]);
  for (let i = 1; i <= 12; i += 1) {
    const id = String(i).padStart(2, '0');
    await look('workstation', id);
    await page.waitForTimeout(250);
    expect.soft(readable(await textContrast(page)), `style ${id}`).toEqual([]);
  }
  await look('workstation', '01');
  for (const id of ['cyan', 'ember', 'aurora', 'mono']) {
    await look('palette', id);
    await page.waitForTimeout(250);
    expect.soft(readable(await textContrast(page)), `palette ${id}`).toEqual([]);
  }
});

for (const width of [360, 1171, 1600]) {
  test(`the style drawer opens inside the window at ${width} px, and Escape gives the focus back`, async ({ page }) => {
    await page.setViewportSize({ width, height: 800 });
    await openScreen(page);
    const button = page.getByRole('button', { name: /style drawer/i });
    await button.click();
    const box = await page.locator('#ws-drawer').boundingBox();
    expect(box.x).toBeGreaterThanOrEqual(0);
    expect(box.y).toBeGreaterThanOrEqual(0);
    expect(box.x + box.width).toBeLessThanOrEqual(width);
    expect(box.y + box.height).toBeLessThanOrEqual(800);
    await page.locator('#ws-drawer .ws-option').nth(4).focus();
    await page.keyboard.press('Escape');
    await expect(page.locator('#ws-drawer')).toHaveCount(0);
    await expect(button).toBeFocused();
  });
}

test('the timeline and its In and Out handles answer the keyboard, and the engine is told once per key press', async ({ page, v2 }) => {
  await openScreen(page);
  const strip = page.getByTestId('timeline-strip');
  const inPoint = page.getByRole('slider', { name: 'In point' });
  const outPoint = page.getByRole('slider', { name: 'Out point' });
  const at = async (slider) => Number(await slider.getAttribute('aria-valuenow'));
  const sent = () => v2.bodiesOf('/api/target/set_frame').map((b) => [b.which, b.frame]);
  const [from, to] = [await at(inPoint), await at(outPoint)];

  await inPoint.focus();
  await page.keyboard.down('ArrowRight');
  for (let i = 0; i < 9; i += 1) await page.keyboard.down('ArrowRight');   // the key repeating
  expect(await at(inPoint)).toBe(from + 10);
  expect(sent()).toEqual([]);
  await page.keyboard.up('ArrowRight');
  await expect.poll(sent).toEqual([['start', from + 10]]);
  await outPoint.focus();
  await page.keyboard.press('Shift+ArrowLeft');
  await expect.poll(sent).toEqual([['start', from + 10], ['end', to - 10]]);

  // Home and End mean the In and Out points here too, as they do on the rest of the page.
  await strip.focus();
  await page.keyboard.press('End');
  await expect(strip).toHaveAttribute('aria-valuenow', String(to - 10));
  await page.keyboard.press('Home');
  await expect(strip).toHaveAttribute('aria-valuenow', String(from + 10));
  await page.keyboard.press('ArrowRight');
  await expect(strip).toHaveAttribute('aria-valuenow', String(from + 11));

  // The handle is drawn 12 px wide and can be grabbed over 24.
  const grab = await inPoint.evaluate((e) => { const b = e.getBoundingClientRect(); return [-5, 5].map((d) => document.elementFromPoint((d < 0 ? b.left : b.right) + d, b.y + b.height / 2) === e); });
  expect(grab).toEqual([true, true]);

  await inPoint.focus();
  await page.keyboard.press('Home');
  await outPoint.focus();
  await page.keyboard.press('End');
  await expect.poll(() => at(outPoint)).toBe(to);
});

test('the filmstrip fills its panel, and the hovered frame is shown above it', async ({ page }) => {
  await openScreen(page);
  const strip = page.getByTestId('timeline-strip');
  const height = async () => (await strip.boundingBox()).height;
  const gutter = page.getByRole('separator', { name: /timeline/i });
  await gutter.focus();
  await page.keyboard.press('End');
  const tall = await height();
  await page.keyboard.press('Home');
  await expect.poll(height).toBeLessThan(tall - 20);
  await page.keyboard.press('Enter');
  await strip.hover();
  // Nothing between the picture and the page may cut it off.
  const shown = await page.locator('.tl-hover').evaluate((e) => {
    const b = e.getBoundingClientRect();
    for (let p = e.parentElement; p; p = p.parentElement) {
      const c = p.getBoundingClientRect();
      if (getComputedStyle(p).overflowY !== 'visible' && (b.top < c.top || b.bottom > c.bottom)) return `cut by .${p.className}`;
    }
    return 'whole';
  });
  expect(shown).toBe('whole');
});

test('switches and sliders stay visible in high-contrast mode', async ({ page }) => {
  await page.emulateMedia({ forcedColors: 'active' });
  await openScreen(page, 'settings');
  const seen = await page.evaluate(() => {
    const bg = (e, pseudo) => getComputedStyle(e, pseudo).backgroundColor;
    const knob = document.querySelector('.switch i');
    return { knob: bg(knob) !== bg(knob.parentElement), slider: getComputedStyle(document.querySelector('.range')).appearance };
  });
  expect(seen).toEqual({ knob: true, slider: 'auto' });
});

test('no screen asks another machine for anything', async ({ page, context }) => {
  const outside = [];
  await context.route((u) => !['127.0.0.1', 'localhost'].includes(u.hostname) && /^(http|ws)/.test(u.protocol), (route) => { outside.push(route.request().url()); return route.abort(); });
  context.on('page', (p) => outside.push(`popup ${p.url()}`));
  for (const { route } of SCREENS) await openScreen(page, route);
  expect(outside).toEqual([]);
  expect(await page.evaluate(async () => (await navigator.serviceWorker?.getRegistrations())?.length || 0)).toBe(0);
});
