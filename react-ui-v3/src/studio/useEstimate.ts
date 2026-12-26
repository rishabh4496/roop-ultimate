import { useRuntimeEstimate, type Estimate } from '../engine';
import { dur } from '../engine/models/format';
import { inOutOf } from '../engine/payload';
import { useRun } from '../engine/run';
import { currentTarget, useStudio } from '../engine/studio';

/** How long this render will take, and the same in words. Empty until there is a clip. */
export function useEstimate(): { estimate: Estimate; words: string } {
  const settings = useStudio((s) => s.settings) ?? {};
  const target = useStudio(currentTarget);
  const faceCount = useStudio((s) => s.preview.faces.length);
  const processing = useRun((s) => s.progress.processing);
  const { a, b } = inOutOf(target);
  const estimate = useRuntimeEstimate({ settings, estFrames: target ? b - a + 1 : 0, faceCount, processing, hasTargets: !!target });
  return { estimate, words: target && estimate.estTotalMs > 0 ? `About ${dur(estimate.estTotalMs / 1000)} for ${(b - a + 1).toLocaleString()} ${a === b ? 'frame' : 'frames'}` : '' };
}
