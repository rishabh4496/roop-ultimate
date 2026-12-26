// What the engine modules expect of a browser, for the unit-engine checks. Import it before any engine module:
// @engine/api.js reads window.location when it loads.
import assert from 'node:assert/strict';
import { askFirst, closeAsk, useAsk } from '../src/state/ask';

const none = () => {};
const mem = new Map<string, string>();
const storage = {
  getItem: (k: string) => mem.get(k) ?? null,
  setItem: (k: string, v: string) => { mem.set(k, String(v)); },
  removeItem: (k: string) => { mem.delete(k); },
  clear: () => mem.clear(),
};

/** An empty browser. Every check file calls it first, because the files share one process. */
export function installBrowser(): void {
  const location = { origin: 'http://127.0.0.1', host: '127.0.0.1', protocol: 'http:', hash: '', search: '', pathname: '/v3/' };
  const browser = { location, localStorage: storage, addEventListener: none, removeEventListener: none, devicePixelRatio: 1, matchMedia: () => ({ matches: false, addEventListener: none, removeEventListener: none }) };
  Object.assign(globalThis, { localStorage: storage, window: Object.assign(globalThis.window ?? {}, browser) });
}
installBrowser();

export const stored = storage;
export const ok = (name: string, condition: unknown, detail: unknown = ''): void => {
  assert.ok(condition, detail === '' ? name : `${name}\n  ${typeof detail === 'string' ? detail : JSON.stringify(detail)}`);
};
export const tick = (ms = 0) => new Promise<void>((resolve) => { setTimeout(resolve, ms); });

export interface Sent { path: string; url: string; method: string; body: Record<string, never> & Record<string, unknown> }
type Answer = (path: string, body: Record<string, unknown>, url: string) => unknown;

/** A pretend engine: `answer(path, body)` gives the JSON; `{ httpStatus }` in it makes the answer an error. */
export function pretendEngine(first: Answer = () => ({})) {
  installBrowser();
  const engine = { requests: [] as Sent[], answer: first, sent: (path: string) => engine.requests.filter((r) => r.path === path) };
  globalThis.fetch = async (input, init) => {
    const url = new URL(String(input));
    const body = typeof init?.body === 'string' ? JSON.parse(init.body) : {};
    engine.requests.push({ path: url.pathname, url: `${url.pathname}${url.search}`, method: init?.method ?? 'GET', body });
    const data = await engine.answer(url.pathname, body, `${url.pathname}${url.search}`);
    const status = (data as { httpStatus?: number } | null)?.httpStatus ?? 200;
    return new Response(JSON.stringify(data), { status, headers: { 'content-type': 'application/json' } });
  };
  return engine;
}

/** Presses the dialog's button, or closes it, as TwoStepDialog does. `yes` gets the question's whole text. Returns the clean-up. */
export const answerWith = (yes: (text: string) => boolean) => useAsk.subscribe(({ ask }) => {
  if (ask) queueMicrotask(async () => { if (yes([ask.title, ...ask.facts].join('\n'))) await ask.run(); closeAsk(); });
});

export default async function () {
  const asked: string[] = [];
  const off = answerWith((text) => { asked.push(text); return true; });
  let ran = false;
  askFirst({ title: 'Delete?', facts: ['one file'], verb: 'Delete', digest: () => '', run: async () => { ran = true; } });
  await tick();
  off();
  ok('the helper presses the button of a question it is asked', ran && asked[0] === 'Delete?\none file' && !useAsk.getState().ask);
}
