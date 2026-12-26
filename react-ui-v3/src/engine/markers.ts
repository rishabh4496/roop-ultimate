// Keyframe markers on the timeline. A marker is a frame where the scene parameters may change: the
// engine's scene cuts plus the ones the user drops with M. Each marker opens the stretch up to the
// next one (models/sceneMarkers.ts sets Lock / Interp values on it), so user markers are stored as
// frames only, in the clip's tool state (`clipFx.markers`); the values stay in overrides and curves.
import { addOverride, removeCurveKey as removeKey, removeOverride, updateOverride } from './legacy';
import type { ClipFx, KeyframeMarker, SceneOverride } from './types';

type MarkerFx = Partial<Pick<ClipFx, 'markers' | 'overrides' | 'curves'>>;

/** Scenes from the cut list and the user's markers: [{ index, start, end, user }] tiling 1..total. */
export function scenesOf(cuts: readonly number[] | null | undefined, total: number, markers: readonly number[] | null = []): KeyframeMarker[] {
  const inside = (f: number) => f > 1 && f <= total;
  const cutSet = new Set((cuts || []).map((c) => Math.round(Number(c))).filter(inside));
  const userSet = new Set((markers || []).map((c) => Math.round(Number(c))).filter(inside));
  const starts = Array.from(new Set([1, ...cutSet, ...userSet])).sort((a, b) => a - b);
  return starts.map((start, i) => ({
    index: i, start, end: i + 1 < starts.length ? starts[i + 1] - 1 : total, user: userSet.has(start) && !cutSet.has(start),
  }));
}

const exactOn = (list: SceneOverride[] | undefined, start: number, end: number) => (list || []).find((o) => o.start === start && o.end === end && !o.bypass);
const sceneAt = (scenes: KeyframeMarker[], frame: number) => scenes.find((s) => frame >= s.start && frame <= s.end) || null;

/**
 * The clipFx patch for a new marker at `frame`; null when that frame already starts a scene.
 * A value locked over the split scene is locked over both halves, so adding a marker changes nothing
 * that renders until a half is edited.
 */
export function addMarker(fx: MarkerFx, cuts: readonly number[], frame: number, total: number): Pick<ClipFx, 'markers' | 'overrides'> | null {
  const f = Math.round(Number(frame));
  const sc = sceneAt(scenesOf(cuts, total, fx.markers), f);
  if (!sc || f <= 1 || f === sc.start) return null;
  let overrides = fx.overrides || [];
  const host = exactOn(overrides, sc.start, sc.end);
  if (host) {
    overrides = updateOverride(overrides, host.id, { end: f - 1 }, total);
    const r = addOverride(overrides, { start: f, end: sc.end, label: `Marker f${f}` }, total);
    overrides = updateOverride(r.list, r.created.id, { params: { ...host.params } }, total);
  }
  return { markers: [...(fx.markers || []), f].sort((a, b) => a - b), overrides };
}

/**
 * The clipFx patch that deletes the user marker at `frame`; null when there is none. The stretch it
 * opened joins the one before it, which keeps its own values; the removed marker's are dropped.
 */
export function removeMarker(fx: MarkerFx, cuts: readonly number[], frame: number, total: number): MarkerFx | null {
  if (!(fx.markers || []).includes(frame)) return null;
  const markers = (fx.markers || []).filter((m) => m !== frame);
  const scenes = scenesOf(cuts, total, fx.markers);
  const gone = scenes.find((s) => s.start === frame);
  if (!gone || !gone.user) return { markers };                 // a scene cut also starts there: values stay
  const before = scenes[gone.index - 1];
  let overrides = fx.overrides || [];
  const removed = exactOn(overrides, gone.start, gone.end);
  if (removed) overrides = removeOverride(overrides, removed.id);
  const host = exactOn(overrides, before.start, before.end);
  if (host) overrides = updateOverride(overrides, host.id, { end: gone.end }, total);
  const curves = Object.fromEntries(Object.entries(fx.curves || {}).map(([k, list]) => [k, list.some((p) => p.frame === frame) ? removeKey(list, frame) : list]));
  return { markers, overrides, curves };
}

/** The marker (scene start) before or after `frame`, for jumping; `frame` itself when there is none. */
export function neighbourMarker(cuts: readonly number[], markers: readonly number[], frame: number, total: number, direction: number): number {
  const starts = scenesOf(cuts, total, markers).map((s) => s.start);
  const hit = direction < 0 ? [...starts].reverse().find((s) => s < frame) : starts.find((s) => s > frame);
  return hit ?? frame;
}
