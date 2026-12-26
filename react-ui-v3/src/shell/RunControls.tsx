import { Pause, Play, Square } from 'lucide-react';
import { Button } from '../ui';
import type { EngineLink } from './engineLink';

/** Pause or resume, and Stop, from any page. Nothing while no render runs. */
export function RunControls({ processing, paused, stopping, busy, control }: Pick<EngineLink, 'processing' | 'paused' | 'stopping' | 'busy' | 'control'>) {
  if (!processing) return null;
  const why = stopping ? 'The render is stopping' : 'Waiting for the engine to answer';
  const off = busy || stopping;
  return (
    <div className="head-group" role="group" aria-label="Render">
      {paused
        ? <Button icon={Play} onClick={() => control('resume')} disabled={off} why={why} data-testid="run-resume">Resume</Button>
        : <Button icon={Pause} onClick={() => control('pause')} disabled={off} why={why} data-testid="run-pause">Pause</Button>}
      <Button icon={Square} variant="danger" onClick={() => control('stop')} disabled={off} why={why} data-testid="run-stop">{stopping ? 'Stopping' : 'Stop'}</Button>
    </div>
  );
}
