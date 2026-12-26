// 1.0's identity-keyframe maths, typed. It ships without types.
import * as track from '@engine/components/faceswap/identityKeyframes.js';
import type { BlendComponent, IdentityKeyframe } from '../engine';

type Keys = readonly IdentityKeyframe[];
type Key = Partial<Pick<IdentityKeyframe, 'curve' | 'bezier' | 'weights'>>;

export const CURVES: readonly string[] = track.CURVES;
export const CURVE_LABELS: Readonly<Record<string, string>> = track.CURVE_LABELS;
export const DEFAULT_BEZIER: readonly number[] = track.DEFAULT_BEZIER;
export const uiFrameOf = (key: IdentityKeyframe): number => track.uiFrameOf(key);
export const frameIndexOf = (uiFrame: number): number => track.frameIndexOf(uiFrame);
export const curvePath = (curve: string, bezier: readonly number[], w: number, h: number, pad: number): string => track.curvePath(curve, bezier, w, h, pad);
export const removeKeyframe = (list: Keys, frameIndex: number): Keys => track.removeKeyframe(list, frameIndex);
export const moveKeyframe = (list: Keys, frameIndex: number, toUiFrame: number, total: number): Keys => track.moveKeyframe(list, frameIndex, toUiFrame, total);
export const updateKeyframe = (list: Keys, frameIndex: number, patch: Key): Keys => track.updateKeyframe(list, frameIndex, patch);
/** Keys the shares in force at `uiFrame`. Null: the track is full. */
export function keyHere(list: Keys, components: readonly BlendComponent[], uiFrame: number, total: number): Keys | null {
  const added = track.addKeyframe(list, uiFrame, track.seedWeightsAt(list, components, uiFrame), total);
  return 'full' in added && added.full ? null : added.list;
}
