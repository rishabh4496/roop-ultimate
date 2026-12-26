// The twelve workstation styles: twelve layouts of the same page. Every screen works in every style, a switch keeps
// what the user was doing, and the engine is sent the same thing whatever the look.
//   ROOP_STYLE_SHOTS=<folder outside the repository>  also saves a picture of every cell for a person to look at.
import { test, expect, DOCK_SCREENS, openScreen, readyStudio, stopEverything } from './fixtures.js';
import { textContrast } from './contrast.js';
import { join } from 'node:path';

const IDS = Array.from({ length: 12 }, (_, i) => String(i + 1).padStart(2, '0'));
const SHOTS = process.env.ROOP_STYLE_SHOTS;
const shot = (page, name) => (SHOTS ? page.screenshot({ path: join(SHOTS, `${name}.png`) }) : null);
const wear = async (page, id) => {
  await page.addInitScript((v) => { if (!sessionStorage.getItem('styled')) { localStorage.setItem('roop.v2.workstation', v); sessionStorage.setItem('styled', '1'); } }, id);
};
const readable = (list) => list.map((t) => `${t.ratio}:1 "${t.text}" (${t.fg} on ${t.bg})`);

// The studio's regions as boxes; a folded side column is its rail.
const regions = (page) => page.evaluate(() => {
  const box = (q) => { const e = document.querySelector(q); if (!e || !e.checkVisibility()) return null; const b = e.getBoundingClientRect(); return b.width && b.height ? { x: b.x, y: b.y, r: b.right, b: b.bottom, w: b.width, h: b.height } : null; };
  const t = (id) => `[data-testid="${id}"]`;
  return {
    folded: [!!box(t('rail-left')), !!box(t('rail-right'))],
    view: box(t('viewport-slot')), time: box(t('timeline-panel')), bar: box(t('layout-bar')),
    left: box(t('studio-left')) || box(t('rail-left')), right: box(t('studio-right')) || box(t('rail-right')),
    extra: box(t('stage-rack')), dock: box('.dock'), rail: box(t('nav-rail')), band: box(t('statusbar')), overlay: getComputedStyle(document.querySelector(t('studio-left'))).position,
  };
});
const overlap = (a, b) => a && b && Math.min(a.r, b.r) - Math.max(a.x, b.x) > 1 && Math.min(a.b, b.b) - Math.max(a.y, b.y) > 1;

// Which side of the picture each region is on, which ones it shares an edge line with, and where the shell's bars are.
function shape(g) {
  const side = (o) => (!o ? '-' : `${o.r <= g.view.x + 1 ? 'left' : o.x >= g.view.r - 1 ? 'right' : 'over'}/${o.b <= g.view.y + 1 ? 'above' : o.y >= g.view.b - 1 ? 'below' : 'beside'}`);
  const [a, b] = [g.left, g.right];
  const pair = a.r <= b.x ? 'l|r' : b.r <= a.x ? 'r|l' : a.b <= b.y ? 'l/r' : 'r/l';
  const under = g.left.y >= g.time.b - 1 ? 'cast under time' : '';
  return [under, side(g.left), side(g.right), side(g.time), side(g.bar), side(g.extra), pair, g.folded.join(), g.overlay, g.time.w > g.view.w + 40 ? 'wide time' : ''].join(' ');
}

for (const width of [1600, 1200]) test(`at ${width} px the twelve styles are twelve layouts: no two place the studio alike, and no region covers another`, async ({ page, v2 }) => {
  await page.setViewportSize({ width, height: 960 });
  await readyStudio(page, v2);
  const shapes = {};
  for (const id of IDS) {
    await expect(page.locator('html')).toHaveAttribute('data-workstation', id);
    await page.waitForTimeout(350);
    const g = await regions(page);
    shapes[id] = shape(g);
    const parts = Object.entries(g).filter(([k, v]) => v && v.w && !['dock', 'rail', 'band'].includes(k));
    for (const [i, [an, a]] of parts.entries()) for (const [bn, b] of parts.slice(i + 1)) expect.soft(overlap(a, b), `${id}: ${an} and ${bn} overlap`).toBeFalsy();
    expect.soft(g.view.w, `${id}: the picture is wide enough`).toBeGreaterThan(400);
    expect.soft(g.view.h, `${id}: the picture is tall enough`).toBeGreaterThan(240);
    await shot(page, `studio-${id}${width === 1600 ? '' : `-${width}`}`);
    await page.keyboard.press('Alt+BracketRight');
  }
  await expect(page.locator('html'), 'the twelfth step wraps').toHaveAttribute('data-workstation', '01');
  expect(new Set(Object.values(shapes)).size, JSON.stringify(shapes, null, 1)).toBe(12);
  expect(v2.errors).toEqual([]);
});

for (const id of IDS) {
  test(`style ${id}: every screen opens, works, shows focus and reads`, async ({ page, v2 }) => {
    await wear(page, id);
    await page.setViewportSize({ width: 1600, height: 960 });
    await openScreen(page);
    const outside = [];
    page.on('request', (r) => { const u = new URL(r.url()); if (/^https?:$/.test(u.protocol) && u.hostname !== '127.0.0.1' && u.hostname !== 'localhost') outside.push(u.href); });
    for (const { route, root } of DOCK_SCREENS) {
      await page.locator(`[data-testid="dock-${route}"], [data-testid="rail-${route}"]`).click();
      await expect(page.getByTestId(root)).toBeVisible();
      await page.waitForTimeout(500);
      // A real control of the screen answers.
      const did = await page.evaluate(() => {
        const main = document.getElementById('main');
        const seen = (e) => !e.disabled && e.checkVisibility({ visibilityProperty: true, opacityProperty: true });
        const e = [...main.querySelectorAll('[role=slider][aria-label=Timeline],input[type=search],input[type=text],input:not([type]),[role=tab][aria-selected=false],button[aria-expanded],button[aria-pressed=false]')].find(seen);
        if (!e) return null;
        e.scrollIntoView({ block: 'center' });
        document.querySelectorAll('[data-cell]').forEach((o) => o.removeAttribute('data-cell'));
        e.setAttribute('data-cell', '');
        return e.matches('input') ? 'type' : e.matches('[role=slider]') ? 'arrow' : 'click';
      });
      const it = page.locator('[data-cell]');
      const read = () => it.evaluate((e) => [e.value, e.ariaSelected, e.ariaExpanded, e.ariaPressed, e.ariaValueNow].join());
      if (did) {
        const before = await read();
        if (did === 'type') await it.fill('zq'); else if (did === 'arrow') { await it.focus(); await page.keyboard.press('Shift+ArrowRight'); } else await it.click();
        await expect.poll(read, `${route}: the control answers`).not.toBe(before);
        if (did === 'type') await it.fill(''); else if (did === 'click') await it.click().catch(() => {});
      }
      // Focus is drawn. Tab from the page body reaches a control that carries an outline, a ring or a border change.
      await page.keyboard.press('Tab');
      const ring = await page.evaluate(() => { const e = document.activeElement; const s = getComputedStyle(e); return e === document.body ? 'nothing focused' : (s.outlineStyle !== 'none' && parseFloat(s.outlineWidth) >= 1) || s.boxShadow !== 'none' || e.matches('.lay-gutter,.lay-fold,.sr-only') ? '' : `${e.tagName} "${(e.ariaLabel || e.innerText || '').slice(0, 30)}" has no visible focus`; });
      expect.soft(ring, route).toBe('');
      const wide = await page.evaluate(() => { const m = document.getElementById('main'); return Math.max(m.scrollWidth - m.clientWidth, document.documentElement.scrollWidth - innerWidth); });
      expect.soft(wide, `${route}: px past the side`).toBeLessThanOrEqual(0);
      expect.soft(readable(await textContrast(page)), `${route}: contrast`).toEqual([]);
      await shot(page, `${id}-${route}`);
    }
    expect(outside).toEqual([]);
    expect(v2.errors).toEqual([]);
  });
}

test('switching styles during a render changes only the look: no request, same nodes, focus and frame', async ({ page, v2 }) => {
  await page.setViewportSize({ width: 1600, height: 960 });
  await readyStudio(page, v2);
  await page.getByTestId('timeline-strip').focus();
  await page.keyboard.press('Shift+ArrowRight');
  await page.getByTestId('run-start').click();
  await expect(page.getByTestId('run-stop').first()).toBeVisible();
  const frame = await page.getByTestId('timeline-strip').getAttribute('aria-valuenow');
  await page.evaluate(() => {
    window.held = ['viewport', 'timeline-strip', 'studio-left', 'studio-right', 'run-deck'].map((t) => document.querySelector(`[data-testid="${t}"]`));
  });
  await page.waitForTimeout(1200);
  await page.getByTestId('timeline-strip').focus();
  const sent = v2.posts.length;
  for (let i = 0; i < 12; i += 1) {
    await page.keyboard.press('Alt+BracketRight');
    await expect(page.getByTestId('run-stop').first(), 'Stop stays available').toBeVisible();
    const kept = await page.evaluate(() => ({ nodes: window.held.every((e) => e.isConnected), focus: document.activeElement?.dataset.testid }));
    expect(kept).toEqual({ nodes: true, focus: 'timeline-strip' });
  }
  expect(v2.posts.slice(sent).map((p) => p.path)).toEqual([]);
  await expect(page.getByTestId('timeline-strip')).toHaveAttribute('aria-valuenow', frame);
  await page.getByTestId('run-stop').first().click();
  await expect.poll(() => v2.posted('/api/stop')).toBe(true);
  await stopEverything(page);
  expect(v2.errors).toEqual([]);
});

// 01 is in every group, so equal groups mean twelve equal requests.
for (const group of [IDS.slice(0, 5), ['01', ...IDS.slice(5, 9)], ['01', ...IDS.slice(9)]]) test(`a render sends the engine the same request in styles ${group.join(', ')}`, async ({ page, v2 }) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 1600, height: 960 });
  await readyStudio(page, v2);
  const bodies = [];
  for (const id of group) {
    while (await page.locator('html').getAttribute('data-workstation') !== id) await page.keyboard.press('Alt+BracketRight');
    // 05 and 11 start with the tools folded: open them from the rail, as a user does.
    if (!await page.getByTestId('run-start').isVisible()) await page.getByTestId('rail-right').getByRole('button').click();
    const n = v2.bodiesOf('/api/swap').length;
    await expect(page.getByTestId('run-start')).toBeEnabled();
    await page.getByTestId('run-start').click();
    await expect.poll(() => v2.bodiesOf('/api/swap').length).toBe(n + 1);
    const { command_id: _, ...body } = v2.bodiesOf('/api/swap').at(-1);
    if (body.processing_selection) delete body.processing_selection.request_id;   // new for every request
    bodies.push(JSON.stringify(body));
    await stopEverything(page);
    await expect(page.getByTestId('run-start')).toBeVisible({ timeout: 15_000 });
  }
  expect(new Set(bodies).size, bodies.join('\n')).toBe(1);
});

// The state sheet: the app's own control classes, labelled, in each state. Nothing here pretends to be a running engine.
test('every style draws each state of a control differently from idle, and readably', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 960 });
  await openScreen(page);
  await page.evaluate(() => {
    const cell = (state, html) => `<div class="panel" style="padding:12px;display:grid;gap:8px;justify-items:start"><span class="field-label">${state}</span><span data-state-cell="${state}" style="padding:8px">${html}</span></div>`;
    const sheet = document.createElement('div');
    sheet.id = 'state-sheet';
    sheet.style.cssText = 'position:fixed;inset:0;z-index:150;display:grid;grid-template-columns:repeat(3,1fr);gap:16px;padding:40px;background:var(--ink-1)';
    sheet.innerHTML = [
      ['idle', '<button class="btn">Control</button>'], ['pressed', '<button class="btn" id="press-me">Control</button>'], ['disabled', '<button class="btn" disabled>Control</button>'],
      ['choice', '<button class="chip" aria-pressed="false">Control</button>'], ['selected', '<button class="chip on" aria-pressed="true">Control</button>'], ['active', '<button class="btn btn-primary">Control</button>'],
      ['paused', '<span class="badge badge-dim">Paused</span>'], ['stale', '<span class="badge badge-warn">Stale</span>'], ['error', '<span class="badge badge-danger">Error</span>'], ['verified', '<span class="badge badge-ok">Verified</span>'],
    ].map(([a, b]) => cell(a, b)).join('');
    document.body.append(sheet);
  });
  for (const id of IDS) {
    await page.mouse.move(2, 2);
    await page.waitForTimeout(650);
    expect.soft(readable(await textContrast(page)), `style ${id}`).toEqual([]);
    const picture = async (state) => (await page.locator(`[data-state-cell="${state}"]`).screenshot()).toString('base64');
    const [idle, disabled, choice, selected] = [await picture('idle'), await picture('disabled'), await picture('choice'), await picture('selected')];
    const b = await page.locator('#press-me').boundingBox();
    await page.mouse.move(b.x + b.width / 2, b.y + 1);
    await page.waitForTimeout(650);
    const hover = await picture('pressed');
    await page.mouse.down();
    await page.waitForTimeout(650);
    expect.soft(await picture('pressed'), `style ${id}: a press shows`).not.toBe(hover);
    const held = await page.locator('#press-me').boundingBox();
    expect.soft(held, `style ${id}: the button stays under the pointer`).toEqual(b);
    await shot(page, `states-${id}`);
    await page.mouse.up();
    expect.soft(disabled, `style ${id}: disabled`).not.toBe(idle);
    expect.soft(selected, `style ${id}: selected`).not.toBe(choice);
    const looks = await page.evaluate(() => {
      const look = (state) => { const s = getComputedStyle(document.querySelector(`[data-state-cell="${state}"] > *`)); return [s.color, s.borderColor, s.backgroundColor, s.backgroundImage].join(); };
      return ['idle', 'active', 'paused', 'stale', 'error', 'verified'].map(look);
    });
    expect.soft(new Set(looks).size, `style ${id}: idle, active, paused, stale, error and verified each have their own colours`).toBe(6);
    await page.evaluate(() => document.activeElement?.blur());
    await page.keyboard.press('Alt+BracketRight');
  }
});

test('the deck: keys only outside text fields, the drawer pictures each layout, sizes are kept per style', async ({ page }) => {
  await page.setViewportSize({ width: 1600, height: 960 });
  await openScreen(page);
  await page.keyboard.press('Alt+BracketLeft');
  await expect(page.locator('html')).toHaveAttribute('data-workstation', '12');
  await expect(page.locator('html')).toHaveAttribute('data-ws-dir', 'prev');
  await page.keyboard.press('Alt+BracketRight');
  await page.locator('#main input[type=search], #main input[type=text]').first().focus();
  await page.keyboard.press('Alt+BracketRight');
  await expect(page.locator('html'), 'typing is not a command').toHaveAttribute('data-workstation', '01');
  await page.locator('#main').focus();

  const gutter = page.getByTestId('gutter-left');
  await gutter.focus();
  await page.keyboard.press('End');
  const wide = await page.getByTestId('studio-left').evaluate((e) => e.getBoundingClientRect().width);
  await page.keyboard.press('Alt+BracketRight');
  await page.waitForTimeout(350);
  expect(await page.getByTestId('studio-left').evaluate((e) => e.getBoundingClientRect().width)).toBeLessThan(wide - 40);
  await page.keyboard.press('Alt+BracketLeft');
  await expect.poll(() => page.getByTestId('studio-left').evaluate((e) => e.getBoundingClientRect().width)).toBeCloseTo(wide, 0);

  await page.keyboard.press('Alt+KeyS');
  const maps = await page.locator('.ws-thumb').evaluateAll((all) => all.map((t) => [...t.children].filter((c) => c.checkVisibility()).map((c) => { const [a, b] = [t.getBoundingClientRect(), c.getBoundingClientRect()]; return [b.x - a.x, b.y - a.y, b.width, b.height].map((v) => Math.round(v / 3)).join(); }).join(';')));
  expect(new Set(maps).size, maps.join('\n')).toBe(12);
});

test('blueprint rulers read real frame pixels, zoomed or not', async ({ page, v2 }) => {
  await wear(page, '12');
  await page.setViewportSize({ width: 1600, height: 960 });
  await readyStudio(page, v2);
  const off = () => page.evaluate(() => {
    const r = document.querySelector('[data-testid="ruler-x"]');
    const s = document.querySelector('[data-pv-stage]').getBoundingClientRect();
    const nat = document.querySelector('[data-pv-stage]').offsetWidth;
    const px = Number(r.dataset.at);                      // a labelled tick, in frame pixels
    return { px, error: Math.abs((r.getBoundingClientRect().x + Number(r.dataset.atX)) - (s.x + (px * s.width) / nat)) };
  });
  const fit = await off();
  expect(fit.px).toBeGreaterThan(0);
  expect(fit.error).toBeLessThan(1.5);
  await page.getByTestId('pv-z100').click();
  await page.waitForTimeout(200);
  expect((await off()).error).toBeLessThan(1.5);
  const [ruler, canvas] = await Promise.all(['ruler-x', 'viewport-canvas'].map((t) => page.getByTestId(t).boundingBox()));
  expect(ruler.y + ruler.height, 'the ruler is outside the picture').toBeLessThanOrEqual(canvas.y + 1);
});

for (const [width, height] of [[360, 800], [768, 1024], [640, 360], [1024, 768], [1280, 720]]) {
  test(`at ${width}x${height} every style keeps Start, the picture and the navigation in reach`, async ({ page, v2 }) => {
    await page.setViewportSize({ width, height });
    await readyStudio(page, v2);
    for (const id of IDS) {
      await page.evaluate((v) => localStorage.setItem('roop.v2.workstation', v), id);
      await page.reload();
      await page.getByTestId('viewport').waitFor();
      await page.waitForTimeout(500);
      const expand = page.getByTestId('rail-right').getByRole('button');
      if (await expand.isVisible()) await expand.click();
      const bad = await page.evaluate(() => {
        const m = document.getElementById('main'); const out = [];
        if (m.scrollWidth > m.clientWidth) out.push(`${m.scrollWidth - m.clientWidth} px past the side`);
        for (const q of ['[data-testid="run-start"]', '[data-testid="viewport-canvas"]', 'nav[aria-label="Main"] button']) {
          const e = document.querySelector(q); e.scrollIntoView({ block: 'center' });
          const b = e.getBoundingClientRect(); const hit = document.elementFromPoint(b.x + b.width / 2, b.y + b.height / 2);
          if (!hit || !(e.contains(hit) || hit.contains(e))) out.push(`${q} is covered or off screen`);
        }
        m.scrollTop = 0;
        return out;
      });
      expect.soft(bad, `style ${id}`).toEqual([]);
      await shot(page, `${width}-${id}`);
    }
    expect(v2.errors).toEqual([]);
  });
}

test('high contrast: every style keeps its buttons, sliders and selected state visible', async ({ page }) => {
  await page.emulateMedia({ forcedColors: 'active' });
  await openScreen(page);
  for (const id of IDS) {
    const bad = await page.evaluate(() => {
      const out = [];
      const each = (q, bad, why) => { const all = [...document.querySelectorAll(q)]; if (!all.length) out.push(`no ${q} on the page`); if (all.some((e) => bad(getComputedStyle(e)))) out.push(why); };
      each('.btn', (s) => s.borderStyle === 'none' || s.borderColor === s.backgroundColor, 'a button has no edge');
      each('[aria-pressed="true"]', (s) => s.outlineStyle === 'none', 'a pressed control looks unpressed');
      each('.range', (s) => s.appearance === 'none', 'a slider is not drawn by the system');
      return out;
    });
    expect.soft(bad, `style ${id}`).toEqual([]);
    await page.keyboard.press('Alt+BracketRight');
  }
});
