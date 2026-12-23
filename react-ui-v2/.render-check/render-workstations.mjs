/**
 * The twelve workstation styles as data (plain node, no browser):
 *   node .render-check/run-module.mjs render-workstations.mjs
 * Twelve different layouts, type pairings and motions; the deck's wrap and direction; stored values that are
 * damaged or old; the spring curves the styles name.
 */
let failures = 0;
const ok = (name, cond, detail = '') => {
  if (!cond) failures += 1;
  console.log(`  ${cond ? 'PASS' : 'FAIL'}  ${name}${cond || !detail ? '' : `\n          ${detail}`}`);
};
const mem = new Map();
const attrs = {};
globalThis.window = globalThis.window || globalThis;
globalThis.localStorage = { getItem: (k) => (mem.has(k) ? mem.get(k) : null), setItem: (k, v) => mem.set(k, String(v)), removeItem: (k) => mem.delete(k) };
globalThis.document = { documentElement: { dataset: attrs, style: { setProperty: () => {} }, classList: { add: () => {}, remove: () => {} }, offsetWidth: 0 } };

mem.set('roop.v2.workstation', '13');
const { WORKSTATIONS, stepWorkstation, sanitizeWorkstation, useWorkstation, springEase } = await import('../src/ui/workstations.js');
const { loadLayout, saveLayout, FLAT } = await import('../src/studio/studioLayout.js');
const { sanitize, migrate, navOf } = await import('../src/shell/prefs.js');

ok('twelve styles, 01 to 12', WORKSTATIONS.map((w) => w.id).join() === Array.from({ length: 12 }, (_, i) => String(i + 1).padStart(2, '0')).join());
const areas = (w) => [...w.grid.matchAll(/"([^"]+)"/g)].map((m) => m[1].trim().split(/\s+/));
for (const w of WORKSTATIONS) {
  const rows = areas(w);
  const named = new Set(rows.flat());
  ok(`${w.id} places every region in a true rectangle`, ['l', 'r', 'bar', 'view', 'tl', 'gy'].every((a) => named.has(a))
    && rows.every((r) => r.length === rows[0].length)
    && [...named].filter((a) => a !== '.').every((a) => {
      const at = rows.flatMap((r, y) => r.flatMap((c, x) => (c === a ? [[x, y]] : [])));
      const [xs, ys] = [at.map((p) => p[0]), at.map((p) => p[1])];
      return (Math.max(...xs) - Math.min(...xs) + 1) * (Math.max(...ys) - Math.min(...ys) + 1) === at.length;
    }), w.grid);
}
// A splitter must move the way its region lies: worked out from the map, compared with what the descriptor says.
for (const w of WORKSTATIONS) {
  const at = (a) => { const p = areas(w).flatMap((r, y) => r.flatMap((c, x) => (c === a ? [[x, y]] : []))); return p.length ? { x: p[0][0], y: p[0][1] } : null; };
  const [l, g1, r, g2, tl, gy] = ['l', 'g1', 'r', 'g2', 'tl', 'gy'].map(at);
  const down = !w.overlay && l.x === g1.x;
  const want = w.overlay ? { l: false, axis: false, r: true, t: tl.y > gy.y } : { l: down ? l.y > g1.y : l.x > g1.x, axis: down, r: r.x > g2.x, t: tl.y > gy.y };
  const has = { l: !!w.l?.rev, axis: w.l?.axis === 'y', r: !!w.r?.rev, t: !!w.t?.rev };
  ok(`${w.id} splitters follow the map`, JSON.stringify(want) === JSON.stringify(has), `${JSON.stringify(want)} is the map, ${JSON.stringify(has)} the descriptor`);
}
const unique = (what, f) => { const v = WORKSTATIONS.map(f); ok(`all twelve differ in ${what}`, new Set(v).size === 12, v.join(' | ')); };
unique('layout', (w) => JSON.stringify([areas(w), w.folds || null, !!w.overlay]));
unique('typefaces', (w) => `${w.fonts.sans}|${w.fonts.mono}|${w.fonts.title || ''}`);
unique('motion', (w) => JSON.stringify(w.motion));
unique('control and surface description', (w) => `${w.surface}|${w.control}`);

ok('next from 12 is 01, previous from 01 is 12', stepWorkstation('12', 1) === '01' && stepWorkstation('01', -1) === '12');
ok('an unknown stored style opens 01', useWorkstation.getState().id === '01' && attrs.workstation === '01' && sanitizeWorkstation(null) === '01' && sanitizeWorkstation({}) === '01');
useWorkstation.getState().go(-1);
ok('previous keeps its direction across the wrap', useWorkstation.getState().id === '12' && useWorkstation.getState().dir === -1 && mem.get('roop.v2.workstation') === '12');
useWorkstation.getState().go(1);
ok('next keeps its direction across the wrap', useWorkstation.getState().id === '01' && useWorkstation.getState().dir === 1);

const points = (css) => css.slice(7, -1).split(',').map(Number);
const snappy = springEase([1, 420, 32]);
const damped = springEase([1, 180, 30]);
ok('a spring starts at 0, ends at 1 and is finite', [snappy, damped].every((s) => { const p = points(s.ease); return p[0] === 0 && p.at(-1) === 1 && p.every(Number.isFinite) && s.ms > 60 && s.ms <= 600; }));
ok('an underdamped spring passes its target, an overdamped one never does', Math.max(...points(snappy.ease)) > 1 && Math.max(...points(damped.ease)) <= 1);

const [w1, w5, w8] = ['01', '05', '08'].map((id) => WORKSTATIONS.find((w) => w.id === id));
mem.set('roop.v2.layout.studio', '{"l":333,"lc":true}');
ok('the sizes saved before the styles had their own belong to 01', loadLayout(w1).l === 333 && loadLayout(w1).lc === true && loadLayout(w5).l === null);
saveLayout(w5, { ...loadLayout(w5), l: 300, lc: false });
ok('each style keeps its own sizes', loadLayout(w5).l === 300 && loadLayout(w5).lc === false && loadLayout(w1).l === 333);
for (const bad of ['{', '[]', '7', '{"l":"wide","r":1e9,"t":null,"lc":"yes"}']) {
  mem.set('roop.v2.layout.studio.08', bad);
  const s = loadLayout(w8);
  ok(`damaged sizes ${bad} fall back`, s.l === null && s.lc === false && (s.r === null || s.r <= 560));
}
ok('a folded pane is the same size in every style', FLAT === 44);
ok('navigation follows the style unless the user chose a place', sanitize(null).nav === 'style' && sanitize({ nav: 'rail' }).nav === 'rail' && sanitize({ nav: 'moon' }).nav === 'style');
ok('a place saved only because it was the old default does not pin the navigation', sanitize(migrate({ nav: 'dock', railCollapsed: false })).nav === 'style' && sanitize(migrate({ nav: 'dock', railCollapsed: false })).railCollapsed === null);
ok('a chosen rail, a hidden navigation and a newer dock choice stay', migrate({ nav: 'rail', railCollapsed: false }).railCollapsed === false && migrate({ nav: 'hidden' }).nav === 'hidden' && migrate({ v: 2, nav: 'dock' }).nav === 'dock');
ok('a style rail needs a wide window, a chosen one does not', navOf({ nav: 'style', railCollapsed: null }, { nav: 'rail', icons: true }, false).nav === 'dock' && navOf({ nav: 'style', railCollapsed: null }, { nav: 'rail', icons: true }, true).collapsed && navOf({ nav: 'rail' }, { nav: 'dock' }, false).nav === 'rail');

console.log(failures ? `${failures} failed` : 'all passed');
globalThis.__RENDER_CHECK_FAILURES__ = failures;
