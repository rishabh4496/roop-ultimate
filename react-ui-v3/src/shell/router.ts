// Addresses: `#/id?query`. The hash is the only state, so Back, a reload and a pasted link all work.
import { useSyncExternalStore } from 'react';

export const PAGE_IDS = ['studio', 'batch', 'library', 'faces', 'models', 'editor', 'outputs', 'history', 'settings', 'live'] as const;
export type PageId = (typeof PAGE_IDS)[number];
export type Query = Record<string, string | number | undefined>;
export interface Route { id: PageId; query: Record<string, string> }

const isPage = (id: string): id is PageId => (PAGE_IDS as readonly string[]).includes(id);

/** An unknown page is the Studio. `model-center` is a 2.0 address people may have kept. */
export function parseRoute(hash: string): Route {
  const raw = hash.replace(/^#\/?/, '');
  const q = raw.indexOf('?');
  const path = q < 0 ? raw : raw.slice(0, q);
  const search = q < 0 ? '' : raw.slice(q + 1);
  const id = path.split('/')[0];
  const query = Object.fromEntries(new URLSearchParams(search));
  if (id === 'model-center') return { id: 'models', query: { tab: 'readiness', ...query } };
  return isPage(id) ? { id, query } : { id: 'studio', query: {} };
}

export function hrefOf(id: PageId, query: Query = {}): string {
  const kept = Object.entries(query).filter((e): e is [string, string | number] => e[1] !== undefined);
  const search = new URLSearchParams(kept.map(([k, v]) => [k, String(v)])).toString();
  return `#/${id}${search ? `?${search}` : ''}`;
}

/** Open a page: `go('settings', { q: 'swap_model' })`. */
export function go(id: PageId, query?: Query): void { window.location.hash = hrefOf(id, query); }

/** Which way a page change moves along the page bar: 1 right, -1 left, 0 the same page. */
export const travel = (from: PageId, to: PageId): number => Math.sign(PAGE_IDS.indexOf(to) - PAGE_IDS.indexOf(from));

const listen = (fn: () => void) => { window.addEventListener('hashchange', fn); return () => window.removeEventListener('hashchange', fn); };
const read = () => window.location.hash;
/** The current page and its query. */
export const useRoute = (): Route => parseRoute(useSyncExternalStore(listen, read));
