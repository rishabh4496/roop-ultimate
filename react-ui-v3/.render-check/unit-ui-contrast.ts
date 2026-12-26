// The palette against its own promise: text at 4.5:1 on every surface step, control edges and the focus ring at 3:1, on both chassis.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';

type Rgb = [number, number, number];
const css = readFileSync(resolve('src/styles/app.css'), 'utf8');
const block = (start: string) => {
  const at = css.indexOf(start);
  assert.ok(at >= 0, `${start} is in app.css`);
  return Object.fromEntries([...css.slice(at, css.indexOf('\n}', at)).matchAll(/--([\w-]+):\s*([^;]+);/g)].map((m) => [m[1], m[2].trim()]));
};
const over = (value: string, under: Rgb): Rgb => {
  if (value.startsWith('#')) return [1, 3, 5].map((i) => parseInt(value.slice(i, i + 2), 16)) as Rgb;
  const [r, g, b, a = 1] = (value.match(/[\d.]+/g) ?? []).map(Number);
  return [r, g, b].map((c, i) => c * a + under[i] * (1 - a)) as Rgb;
};
const light = (c: Rgb) => c.reduce((sum, v, i) => { const s = v / 255; return sum + [0.2126, 0.7152, 0.0722][i] * (s <= 0.04045 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4); }, 0);
const contrast = (a: Rgb, b: Rgb) => { const [hi, lo] = [light(a), light(b)].sort((x, y) => y - x); return (hi + 0.05) / (lo + 0.05); };

export default function () {
  const carbon = block(':root {');
  for (const [name, tokens] of [['carbon', carbon], ['surround', { ...carbon, ...block(":root[data-chassis='surround']") }]] as const) {
    const check = (token: string, surface: string, least: number) => {
      const under = over(tokens[surface], [0, 0, 0]);
      const got = contrast(over(tokens[token], under), under);
      assert.ok(got >= least, `${name}: ${token} on ${surface} is ${got.toFixed(2)}, needs ${least}`);
    };
    for (const surface of ['chassis', 'panel', 'raised', 'lifted', 'well']) {
      for (const token of ['text', 'text-2', 'text-3', 'tally-program', 'tally-ready', 'caution']) check(token, surface, 4.5);
      for (const token of ['engrave', 'series-1', 'series-2', 'series-3']) check(token, surface, 3);
    }
    for (const surface of ['chassis', 'panel', 'raised', 'well']) check('edge', surface, 3);
    check('on-key', 'key', 4.5);
    check('on-engrave', 'engrave', 4.5);
  }
}
