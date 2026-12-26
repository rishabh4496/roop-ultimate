import { useCallback, useEffect, useRef, useState } from 'react';
import { create } from 'zustand';
import { isAbort, isEngineError, messageOf, postJSON } from '../api';
import type { EngineMeta, Settings, StudioInput } from '../types';
import { buildPreviewPayload } from '../payload';
import { authorizePreview } from '../consent';
import { useStudio } from '../studio';

// ── The 3x3 parameter sweep (1.0's "Parameter Sweep (3×3 Grid)") ────────────
// Two settings, three values each: /api/preview/sweep swaps the frame nine times in ONE request (detection
// and the alignment crop are done once) and returns the nine face crops. The Grid mode's "Sweep" kind
// shows them as a 3x3 with the X values across and the Y values down; a tile's Use applies both values.
//
// The parameters are 1.0's list (faceswap/sweepParameters.js), checked against what the endpoint actually
// does with each one on 2026-12-11 (api.preview_sweep):
//   * the six with a roop.globals attribute (blend_ratio, mask_erode_dilate_radius, the Restore Ultra
//     weight, specular recovery, skin warmth, gaze follow) are set per tile and read by the engine there;
//   * swap_model reaches ProcessOptions per tile;
//   * 1.0's "Similarity Threshold" swept `max_face_distance`, which the endpoint writes into the tile
//     payload while the swap reads `face_distance`: nine identical tiles. It is sent here as
//     `face_distance` (WIRE) and applied back as `max_face_distance`;
//   * 1.0's "Mask Feather" (face_mask_blend) is LEFT OUT: the endpoint applies the mask offsets once, from
//     the base payload, before the tile loop, so every tile gets the same feather. It needs an engine fix.
// 1.0's categorical swapper list had "ghost", which is no model; the engine's own list is used instead.

/** id = the setting, wire = the key the endpoint must receive (when it differs), needs = when it acts. */
export type SweepValue = number | string;
export interface SweepParam {
  id: string; wire?: string; label: string; min?: number; max?: number; step?: number;
  list?: 'swap_models'; defaults: SweepValue[]; needs?: (settings: Settings | null | undefined) => string | null;
}
export const SWEEP_PARAMS: readonly SweepParam[] = [
  { id: 'blend_ratio', label: 'Blend', min: 0, max: 1, step: 0.05, defaults: [0.4, 0.75, 1] },
  { id: 'mask_erode_dilate_radius', label: 'Mask erode / dilate', min: -20, max: 20, step: 1, defaults: [-8, 0, 8] },
  { id: 'restore_ultra_detail_weight', label: 'Restore Ultra detail', min: 0, max: 1, step: 0.05, defaults: [0.25, 0.65, 1],
    needs: (st) => (st?.selected_enhancer === 'Restore Ultra' ? null : 'acts only with the Restore Ultra enhancer') },
  { id: 'specular_highlight_recovery', label: 'Specular recovery', min: 0, max: 1, step: 0.05, defaults: [0, 0.5, 1] },
  // The engine's scale is -100..100 (procmgr_color.py clips to it and divides by 100), as 1.0's slider;
  // a -1..1 sweep moved it by 1% and gave nine identical tiles.
  { id: 'skin_tone_warmth', label: 'Skin warmth', min: -100, max: 100, step: 5, defaults: [-50, 0, 50] },
  { id: 'expression_gaze_follow', label: 'Gaze follow', min: 0, max: 1, step: 0.05, defaults: [0, 0.5, 1] },
  { id: 'max_face_distance', wire: 'face_distance', label: 'Similarity threshold', min: 0.2, max: 1, step: 0.05, defaults: [0.45, 0.65, 0.85] },
  { id: 'swap_model', label: 'Swapper', list: 'swap_models', defaults: ['realswap', 'inswapper', 'hyperswap'] },
];
export const paramOf = (id: string | null | undefined): SweepParam | null => SWEEP_PARAMS.find((p) => p.id === id) || null;
export const wireOf = (p: SweepParam): string => p.wire || p.id;
export const isCategorical = (p: SweepParam): boolean => !!p.list;
export const optionsOf = (p: SweepParam, meta: EngineMeta | null | undefined): SweepValue[] => {
  const list = p.list ? meta?.[p.list] : undefined;
  return Array.isArray(list) && list.length ? list : p.defaults;
};
export const fmtValue = (v: SweepValue): string => (typeof v === 'number' ? String(Math.round(v * 1000) / 1000) : String(v));

const clampTo = (p: SweepParam, v: number) => Math.min(p.max!, Math.max(p.min!, v));
function validValues(p: SweepParam, v: unknown): v is SweepValue[] {
  if (!Array.isArray(v) || v.length !== 3) return false;
  return isCategorical(p) ? v.every((x) => typeof x === 'string' && x) : v.every((x) => Number.isFinite(x) && x >= p.min! && x <= p.max!);
}

// ── persisted axes (localStorage `roop.v3.preview.sweep`) ──────────────────
const KEY = 'roop.v3.preview.sweep';
export interface SweepAxis { id: string; values: SweepValue[] }
export interface SweepAxes { x: SweepAxis; y: SweepAxis }
const axis = (id: string): SweepAxis => ({ id, values: [...paramOf(id)!.defaults] });
const DEFAULTS = (): SweepAxes => ({ x: axis('blend_ratio'), y: axis('mask_erode_dilate_radius') });

function sanitize(raw: Partial<Record<string, Partial<SweepAxis>>> | SweepAxes | null): SweepAxes {
  const out = DEFAULTS();
  for (const k of ['x', 'y'] as const) {
    const p = paramOf(raw?.[k]?.id);
    const values = raw?.[k]?.values;
    if (p) out[k] = { id: p.id, values: validValues(p, values) ? [...values] : [...p.defaults] };
  }
  if (out.x.id === out.y.id) out.y = out.x.id === 'mask_erode_dilate_radius' ? axis('blend_ratio') : axis('mask_erode_dilate_radius');
  return out;
}
const load = () => { try { return sanitize(JSON.parse(localStorage.getItem(KEY) ?? 'null')); } catch { return DEFAULTS(); } };
const save = (st: SweepAxes) => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch { /* storage unavailable */ } };

export interface SweepPrefs extends SweepAxes {
  setParam: (axis: 'x' | 'y', id: string) => void;
  setValue: (axis: 'x' | 'y', index: number, value: SweepValue) => void;
  swapAxes: () => void;
  reset: () => void;
}
export const useSweepPrefs = create<SweepPrefs>((set, get) => ({
  ...load(),
  /** Pick the parameter on an axis (its values reset to that parameter's defaults). The other axis may
   *  not sweep the same parameter: picking it swaps the two axes. */
  setParam: (k, id) => {
    const other = k === 'x' ? 'y' : 'x';
    const cur = { x: get().x, y: get().y };
    const next = cur[other].id === id ? { [k]: cur[other], [other]: cur[k] } : { ...cur, [k]: axis(id) };
    const s = sanitize(next);
    save(s); set(s);
  },
  setValue: (k, i, value) => {
    const cur = { x: get().x, y: get().y };
    const p = paramOf(cur[k].id)!;
    const v = isCategorical(p) ? String(value) : clampTo(p, Number(value));
    if (!isCategorical(p) && !Number.isFinite(v)) return;
    const values = cur[k].values.map((x, j) => (j === i ? v : x));
    const s = sanitize({ ...cur, [k]: { ...cur[k], values } });
    save(s); set(s);
  },
  swapAxes: () => { const s = sanitize({ x: get().y, y: get().x }); save(s); set(s); },
  reset: () => { const s = DEFAULTS(); save(s); set(s); },
}));

/** The /api/preview/sweep body: the preview body for this frame plus the two axes. Exported for tests. */
export function sweepRequest(s: StudioInput, frame: number, x: SweepAxis, y: SweepAxis, previewConsentId: string | null = null) {
  const px = paramOf(x.id)!;
  const py = paramOf(y.id)!;
  return {
    ...buildPreviewPayload(s, { frame, swap: true }),
    ...(previewConsentId ? { preview_consent_id: previewConsentId } : {}),
    x_param: wireOf(px), x_values: x.values,
    y_param: wireOf(py), y_values: y.values,
  };
}

export interface SweepTile { x_value: SweepValue; y_value: SweepValue; image?: string; [key: string]: unknown }
interface SweepReply { tiles: SweepTile[]; message?: string; [key: string]: unknown }
export interface SweepResult extends SweepReply { axes: SweepAxes }

/** A tile's recipe in setting names (the endpoint answers in wire names). */
export function recipeOf(tile: Pick<SweepTile, 'x_value' | 'y_value'>, x: Pick<SweepAxis, 'id'>, y: Pick<SweepAxis, 'id'>): Record<string, SweepValue> {
  return { [x.id]: tile.x_value, [y.id]: tile.y_value };
}

const CACHE_MAX = 6;
const cache = new Map<string, { result: SweepResult; ms: number }>();
function fnv(str: string): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  return (h >>> 0).toString(36);
}
const errorText = (e: unknown): string => {
  const body = isEngineError(e) ? e.body : null;
  if (isEngineError(e) && e.status === 409 && body?.render_active) return 'a render is running - the sweep waits for it';
  return String(body?.message || messageOf(e) || 'the sweep failed');
};

export interface SweepState { result: SweepResult | null; loading: boolean; startedAt: number; error: string | null; ms: number | null; cached: boolean }

/**
 * Runs the sweep for the current frame and axes. It runs on its own when they change (debounced: nine
 * swaps is the heaviest preview there is), never while scrubbing or rendering.
 * Returns { result, loading, startedAt, error, ms, cached, rerun }.
 */
export function useSweep({ enabled, frame, deps }: { enabled: boolean; frame: number; deps: unknown }): SweepState & { rerun: () => void } {
  const x = useSweepPrefs((p) => p.x);
  const y = useSweepPrefs((p) => p.y);
  const [st, setSt] = useState<SweepState>({ result: null, loading: false, startedAt: 0, error: null, ms: null, cached: false });
  const [nonce, setNonce] = useState(0);
  const force = useRef(false);   // one explicit Run: skip the cache and the debounce, once
  const run = useRef(0);
  const sig = JSON.stringify([enabled, frame, deps, x, y]);

  useEffect(() => {
    if (!enabled) return undefined;
    const forced = force.current;
    force.current = false;
    const id = ++run.current;
    const ctrl = new AbortController();
    const live = () => run.current === id && !ctrl.signal.aborted;
    const timer = setTimeout(async () => {
      const studio = useStudio.getState();
      const body: Record<string, unknown> = sweepRequest(studio, frame, x, y);
      let previewConsentId: string | null;
      try { previewConsentId = await authorizePreview(buildPreviewPayload(studio, { frame, swap: true }), studio); }
      catch (e) {
        if (live()) setSt((p) => ({ ...p, loading: false, error: errorText(e) }));
        return;
      }
      if (!live()) return;
      if (!previewConsentId) {
        setSt((p) => ({ ...p, loading: false, error: 'Preview authorization cancelled' }));
        return;
      }
      body.preview_consent_id = previewConsentId;
      // Every tile overrides the two swept keys, so their base values cannot change a tile: leave them out
      // of the key, or applying a tile (which sets exactly those) would re-run nine identical swaps.
      const keyBody = { ...body };
      for (const p of [paramOf(x.id)!, paramOf(y.id)!]) { delete keyBody[p.id]; delete keyBody[wireOf(p)]; }
      const key = fnv(JSON.stringify(keyBody));
      const hit = forced ? undefined : cache.get(key);
      if (hit) {
        setSt({ result: hit.result, loading: false, startedAt: 0, error: null, ms: hit.ms, cached: true });
        return;
      }
      const startedAt = performance.now();
      setSt((p) => ({ ...p, loading: true, startedAt, error: null }));
      try {
        const res = await postJSON<SweepReply | null>('/api/preview/sweep', body, { timeout: 0, signal: ctrl.signal });
        if (!live()) return;
        if (!Array.isArray(res?.tiles) || res.tiles.length !== 9) throw new Error(res?.message || 'the engine returned no tiles');
        const ms = Math.round(performance.now() - startedAt);
        // The axes as requested (the engine echoes wire names): what the tiles' Use applies.
        const result = { ...res, axes: { x, y } };
        cache.delete(key); cache.set(key, { result, ms });
        while (cache.size > CACHE_MAX) cache.delete(cache.keys().next().value!);
        setSt({ result, loading: false, startedAt: 0, error: null, ms, cached: false });
      } catch (e) {
        if (!live() || isAbort(e)) return;
        setSt((p) => ({ ...p, loading: false, error: errorText(e) }));
      }
    }, forced ? 0 : 650);
    return () => { clearTimeout(timer); ctrl.abort(); };
  }, [sig, nonce]); // eslint-disable-line react-hooks/exhaustive-deps

  const rerun = useCallback(() => { force.current = true; setNonce((n) => n + 1); }, []);
  return { ...st, rerun };
}
