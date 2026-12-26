// The picture of an output on its card. A video shows its first frame and plays, without sound, while the pointer is on it.
import { useState } from 'react';
import { useStore } from 'zustand';
import { motionStore } from '@motion3d/motionGovernor';
import type { OutputFile } from '../engine';
import { setDuration } from '../engine/models/durations';
import { FrameImg } from '../ui';
import { kindOf } from './facts';
import { srcOf } from './files';

export function Thumb({ file }: { file: OutputFile }) {
  const [unavailable, setUnavailable] = useState(false);
  const still = useStore(motionStore, (s) => s.reduced || s.rendering || s.tier === 'lite');
  const kind = kindOf(file);
  if (kind === 'image') return <FrameImg src={srcOf(file)} alt="" className="size-full" />;
  if (kind === 'file') return <span className="thumb-none">No picture</span>;
  if (unavailable) return <span className="thumb-none">Video preview unavailable</span>;
  return (
    <video className="thumb" src={`${srcOf(file)}#t=0.001`} muted loop playsInline preload="metadata" aria-hidden="true" tabIndex={-1}
      onError={() => setUnavailable(true)} onLoadedMetadata={(e) => setDuration(file, e.currentTarget.duration)}
      onPointerEnter={(e) => { if (!still) e.currentTarget.play().catch(() => {}); }} onPointerLeave={(e) => { e.currentTarget.pause(); e.currentTarget.currentTime = 0.001; }} />
  );
}
