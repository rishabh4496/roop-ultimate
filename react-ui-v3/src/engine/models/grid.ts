import { useEffect, useRef, useState } from 'react';
import { create } from 'zustand';
import { isEngineError, messageOf, postJSON } from '../api';
import type { EngineMeta, PreviewPayload, StudioInput } from '../types';
import { buildPreviewPayload } from '../payload';
import { authorizePreview } from '../consent';
import { useStudio } from '../studio';
import { UPSCALERS } from './upscalers';

// ── The viewport's comparison grid ──────────────────────────────────────────
// React UI 1.0's Face Swap screen had four comparison grids (Enhancer, Mask, Swapper, Upscale Grid): the
// frame under the playhead rendered once per chosen variant, up to four, with every OTHER setting held
// fixed, so the panes differ by exactly one thing. This client puts them in the viewport as the Grid mode.
//
//   * enhancer / mask / swapper: one /api/preview per pane, the varied key overridden on top of the
//     settings in force at this frame (scene override + curves), see buildPreviewPayload's `override`;
//   * stages: the same swap stopped early, as the engine itself does it (/api/preview solo_stage): the untouched frame, the raw
//     swap (no mask engine, restorer or lighting), the restored swap (no lighting) and the final preview. Nothing to choose, so no Use;
//   * upscale: the swap is NOT re-run per pane. The pane upscales the viewport's own swap preview with
//     /api/preview_upscale (one swap + N upscales), which isolates the upscaler, as 1.0 did.
//
// Panes render one at a time, in order (the engine serialises previews anyway, and one finished pane is
// worth more than four half-done ones). A new frame, setting or selection aborts the run in flight; the
// panes keep their last picture, dimmed, until the new one lands.

export const MAX_PANES = 4;

export { UPSCALERS };
const UPSCALER_VALUES = UPSCALERS.map((u) => u.value);

/**
 * id, caption, the settings key a pane varies (null: upscale), the /api/meta list of legal values, and
 * 1.0's default selection for that grid.
 */
export type GridKindId = 'enhancer' | 'mask' | 'swapper' | 'stages' | 'upscale' | 'sweep';
export interface GridKind { id: GridKindId; label: string; key: string | null; list: 'enhancers' | 'mask_engines' | 'swap_models' | null; defaults: string[] }
export const GRID_KINDS: readonly GridKind[] = [
  { id: 'enhancer', label: 'Enhancer', key: 'selected_enhancer', list: 'enhancers', defaults: ['None', 'GPEN', 'Restoreformer++', 'GFPGAN'] },
  { id: 'mask', label: 'Mask', key: 'mask_engine', list: 'mask_engines', defaults: ['None', 'DFL XSeg', 'Face Occluder', 'Face Parser (BiSeNet)'] },
  { id: 'swapper', label: 'Swapper', key: 'swap_model', list: 'swap_models', defaults: ['inswapper', 'reswapper', 'hyperswap', 'simswap'] },
  { id: 'stages', label: 'Stages', key: null, list: null, defaults: ['original', 'swap', 'restore', 'final'] },
  { id: 'upscale', label: 'Upscale', key: null, list: null, defaults: ['esrganx2', 'esrganx4'] },
  // Two settings x three values on the face crop, in one request: see sweep.js. It has no variant list.
  { id: 'sweep', label: 'Sweep 3×3', key: null, list: null, defaults: [] },
];
const STAGE_LABEL: Record<string, string> = { original: 'Original', swap: 'Swap only', restore: 'Restored', final: 'Final preview' };
export const kindOf = (id: string | null | undefined): GridKind => GRID_KINDS.find((k) => k.id === id) || GRID_KINDS[0]!;

/** The values a kind may take: the engine's own list from /api/meta (upscale: the fixed table above). */
export function optionsFor(kind: GridKind, meta: EngineMeta | null | undefined): string[] {
  if (kind.id === 'sweep') return [];
  if (kind.id === 'stages') return kind.defaults;
  if (kind.id === 'upscale') return UPSCALER_VALUES;
  const list = kind.list ? meta?.[kind.list] : undefined;
  return Array.isArray(list) && list.length ? list : kind.defaults;
}
export const labelOf = (kind: GridKind, value: string): string => (kind.id === 'stages' ? STAGE_LABEL[value] || value : kind.id === 'upscale' ? UPSCALERS.find((u) => u.value === value)?.label || value : value);

// ── persisted choice (localStorage `roop.v3.preview.grid`) ──────────────────
const KEY = 'roop.v3.preview.grid';
type GridSelection = Record<GridKindId, string[]>;
interface GridChoice { kind: GridKindId; sel: GridSelection }
const validSel = (v: unknown): v is string[] => Array.isArray(v) && v.length >= 1 && v.length <= MAX_PANES && v.every((x) => typeof x === 'string') && new Set(v).size === v.length;

function sanitize(raw: { kind?: unknown; sel?: Partial<Record<string, unknown>> } | null): GridChoice {
  const out: GridChoice = { kind: GRID_KINDS[0]!.id, sel: Object.fromEntries(GRID_KINDS.map((k) => [k.id, [...k.defaults]])) as GridSelection };
  if (!raw || typeof raw !== 'object') return out;
  if (GRID_KINDS.some((k) => k.id === raw.kind)) out.kind = raw.kind as GridKindId;
  for (const k of GRID_KINDS) {
    const v = raw.sel?.[k.id];
    // An id this build does not know (an upscaler from an older one) would make a pane that can never resolve.
    const known = k.id === 'upscale' ? UPSCALER_VALUES : k.id === 'stages' ? k.defaults : null;
    if (validSel(v) && (!known || v.every((x) => known.includes(x)))) out.sel[k.id] = v;
  }
  return out;
}
const load = () => { try { return sanitize(JSON.parse(localStorage.getItem(KEY) ?? 'null')); } catch { return sanitize(null); } };
const save = (st: GridChoice) => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch { /* storage unavailable: in-memory only */ } };

export interface GridPrefs extends GridChoice {
  setKind: (kind: GridKindId) => void;
  toggle: (value: string) => string | null;
}
export const useGridPrefs = create<GridPrefs>((set, get) => ({
  ...load(),
  setKind: (kind) => { const next = sanitize({ ...get(), kind }); save(next); set(next); },
  /** Add or remove one value. Returns a reason when refused (the last pane, or a fifth one). */
  toggle: (value) => {
    const { kind, sel } = get();
    const cur = sel[kind] || [];
    let list: string[];
    if (cur.includes(value)) {
      if (cur.length <= 1) return 'The grid needs at least one pane';
      list = cur.filter((v) => v !== value);
    } else {
      if (cur.length >= MAX_PANES) return `The grid shows at most ${MAX_PANES} panes: remove one first`;
      list = [...cur, value];
    }
    const next = sanitize({ kind, sel: { ...sel, [kind]: list } });
    save(next);
    set(next);
    return null;
  },
}));

// ── pane cache ──────────────────────────────────────────────────────────────
// Keyed by the exact request (FNV-1a of the body), so a pane comes back instantly when you return to a
// frame / setting you already rendered, and never shows a picture made from a different request.
const CACHE_MAX = 24;
const cache = new Map<string, { src: string; ms: number }>();
const remember = (k: string, v: { src: string; ms: number }) => {
  cache.delete(k);
  cache.set(k, v);
  while (cache.size > CACHE_MAX) cache.delete(cache.keys().next().value!);
};
function fnv(str: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return (h >>> 0).toString(36);
}
// The upscale panes key on the base picture. Hashing a megabyte data URL per pane per render is waste:
// the base gets a serial number the first time it is seen instead.
let lastBase: string | null = null;
let baseSerial = 0;
const baseId = (img: string) => { if (img !== lastBase) { lastBase = img; baseSerial += 1; } return baseSerial; };

export interface PaneRequest { path: string; body: Omit<Partial<PreviewPayload>, 'preview_consent_id'> & Record<string, unknown>; key: string }
/** The request each pane makes, or null when it cannot make one yet. Exported for the tests. */
export function paneRequest(kind: GridKind, value: string, s: StudioInput, frame: number, base: string | null | undefined, previewConsentId: string | null = null): PaneRequest | null {
  if (kind.id === 'upscale') {
    if (!base) return null;
    return { path: '/api/preview_upscale', body: { image: base, subtype: value, preview_consent_id: previewConsentId }, key: `u|${value}|${baseId(base)}|${previewConsentId || ''}` };
  }
  const stages = kind.id === 'stages';
  if (stages && value !== 'original' && !s.sources?.length) return null;   // without a source every stage would be the original again
  const body = buildPreviewPayload(s, { frame, swap: !!s.sources?.length && !(stages && value === 'original'), override: stages ? undefined : { [kind.key!]: value } });
  if (stages && (value === 'swap' || value === 'restore')) body.solo_stage = value;
  if (previewConsentId) body.preview_consent_id = previewConsentId;
  return { path: '/api/preview', body, key: `p|${kind.id}|${value}|${fnv(JSON.stringify(body))}` };
}

const errorText = (e: unknown) => (isEngineError(e) && e.status === 409 && e.body?.render_active ? 'render running' : messageOf(e) || 'failed');

export interface GridPane {
  src?: string | null; ms?: number; cached?: boolean; loading?: boolean; startedAt?: number; error?: string | null;
  /** The upscale panes wait for the viewport's own swap preview. */
  waiting?: boolean;
}
export interface GridPanesInput {
  enabled: boolean; kind: GridKind; values: string[]; frame: number; deps: unknown;
  /** The viewport's own swap preview (data URL): what the upscale panes enlarge. */
  base?: string | null;
}
type Panes = Record<string, GridPane>;

/**
 * The grid's panes: `{ [value]: { src, ms, cached, loading, startedAt, error } }`.
 * `deps` is the viewport's preview dependency key (anything that would change the swap).
 */
export function useGridPanes({ enabled, kind, values, frame, deps, base }: GridPanesInput): Panes {
  const [panes, setPanes] = useState<Panes>({});
  const run = useRef(0);
  const sig = JSON.stringify([enabled, kind.id, values, frame, deps, kind.id === 'upscale' ? (base ? baseId(base) : 0) : 0]);

  useEffect(() => {
    if (!enabled) return undefined;
    const id = ++run.current;
    const ctrl = new AbortController();
    const live = () => run.current === id && !ctrl.signal.aborted;
    // Drop panes no longer chosen; keep the rest (dimmed) until their new picture lands.
    setPanes((prev) => Object.fromEntries(values.filter((v) => prev[v]).map((v) => [v, { ...prev[v], loading: false, error: null }])));

    const timer = setTimeout(async () => {
      const studio = useStudio.getState();
      if (kind.id === 'upscale' && !base) {
        setPanes((p) => Object.fromEntries(values.map((value) => [value, {
          ...p[value], loading: false, error: null, waiting: true,
        }])));
        return;
      }
      const scopePayload = buildPreviewPayload(studio, { frame, swap: true });
      let previewConsentId: string | null = null;
      try {
        if (kind.id === 'upscale' || studio.sources.length > 0) {
          previewConsentId = await authorizePreview(scopePayload, studio);
        }
      } catch (e) {
        if (live()) setPanes((p) => Object.fromEntries(values.map((value) => [value, {
          ...p[value], loading: false, error: messageOf(e) || 'authorization failed', waiting: false,
        }])));
        return;
      }
      if (!live()) return;
      if ((kind.id === 'upscale' || studio.sources.length > 0) && !previewConsentId) {
        setPanes((p) => Object.fromEntries(values.map((value) => [value, {
          ...p[value], loading: false, error: 'Preview authorization cancelled', waiting: false,
        }])));
        return;
      }
      for (const value of values) {
        if (!live()) return;
        const req = paneRequest(kind, value, useStudio.getState(), frame, base, previewConsentId);
        if (!req) { setPanes((p) => ({ ...p, [value]: { ...p[value], loading: false, error: null, waiting: true } })); continue; }
        const hit = cache.get(req.key);
        if (hit) {
          remember(req.key, hit);
          setPanes((p) => ({ ...p, [value]: { src: hit.src, ms: hit.ms, cached: true, loading: false, error: null } }));
          continue;
        }
        const startedAt = performance.now();
        setPanes((p) => ({ ...p, [value]: { ...p[value], loading: true, startedAt, error: null, waiting: false } }));
        try {
          const res = await postJSON<{ image?: string; message?: string; solo_stage?: string } | null>(req.path, req.body, { timeout: 0, signal: ctrl.signal });
          if (!live()) return;
          const ms = Math.round(performance.now() - startedAt);
          // An engine that does not stop at the stage would show the finished preview under its name.
          if (req.body.solo_stage && res?.solo_stage !== req.body.solo_stage) {
            setPanes((p) => ({ ...p, [value]: { ...p[value], src: null, loading: false, error: 'the engine did not return this stage' } }));
          } else if (res?.image) {
            remember(req.key, { src: res.image, ms });
            setPanes((p) => ({ ...p, [value]: { src: res.image, ms, cached: false, loading: false, error: null } }));
          } else {
            setPanes((p) => ({ ...p, [value]: { ...p[value], loading: false, error: res?.message || 'no picture returned' } }));
          }
        } catch (e) {
          if (!live()) return;
          // One pane failing is normal (a swapper model may be unavailable, SAM2-tracked masking needs a
          // video pre-pass): it says so in its own pane and the others carry on.
          setPanes((p) => ({ ...p, [value]: { ...p[value], loading: false, error: errorText(e) } }));
          if (isEngineError(e) && e.status === 409) return;   // a render started: every later pane would be refused too
        }
      }
    }, 260);

    return () => { clearTimeout(timer); ctrl.abort(); };
  }, [sig]); // eslint-disable-line react-hooks/exhaustive-deps

  return panes;
}
