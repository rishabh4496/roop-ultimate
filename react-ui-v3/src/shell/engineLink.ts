// The one seam between the shell and the engine stores. App.tsx reads the engine through this hook only.
import { useEffect } from 'react';
import { getJSON, messageOf } from '../engine/api';
import { useShellStatus, useStatusPolls } from '../engine/models/status';
import { useRun, useRunSync } from '../engine/run';
import { useStudio } from '../engine/studio';
import { termLog } from '@state/termFeed';

export interface EngineLink {
  /** Null until the engine has answered or failed once. */
  online: boolean | null;
  /** Offline because it takes connections but does not reply: it is busy, not gone. */
  stalled: boolean;
  /** Live numbers arrive by socket, not by polling. */
  socket: boolean;
  /** "tensorrt", "cuda"; null until known. */
  provider: string | null;
  clip: string | null;
  processing: boolean;
  /** Paused, or asked to. */
  paused: boolean;
  stopping: boolean;
  /** A control request is on its way. */
  busy: boolean;
  /** Jobs waiting in the batch. */
  queued: number;
  control: (action: 'pause' | 'resume' | 'stop') => void;
  /** Ask the engine if it is back. It sets `online`. */
  reconnect: () => Promise<unknown>;
}

const control: EngineLink['control'] = (action) => { void useRun.getState().control(action); };

async function reconnect(): Promise<void> {
  await getJSON('/api/progress', { timeout: 8000 });
  useRun.setState({ online: true, stalled: false });
}

/** The first load. After an outage: what was edited meanwhile goes out, and what changed comes in. */
async function load(): Promise<void> {
  const studio = useStudio.getState();
  try {
    if (!studio.booted) await studio.boot();
    else { await studio.settle(); await studio.syncSettings(); await studio.refresh(); }
  } catch (e) {
    termLog(`engine: ${messageOf(e)}`, 'error', 'net');
    useRun.setState({ online: false }); // the offline banner asks again
  }
}

/** Mount once (App): it owns the engine's socket, its polls and the first load. */
export function useEngineLink(): EngineLink {
  useRunSync();
  const online = useRun((s) => s.online);
  const stalled = useRun((s) => s.stalled);
  const socket = useRun((s) => s.socket);
  const busy = useRun((s) => !!s.busy);
  const processing = useRun((s) => s.progress.processing);
  const paused = useRun((s) => s.progress.paused || s.progress.pause_requested);
  const stopping = useRun((s) => s.progress.stop_requested);
  const booted = useStudio((s) => s.booted);
  const provider = useStudio((s) => s.meta?.active_provider);
  const clip = useStudio((s) => s.targets[s.selectedTarget]?.name);
  const queued = useShellStatus((s) => s.queue.pending);
  useStatusPolls({ enabled: booted, processing, telemetry: false });
  useEffect(() => { if (online) void load(); }, [online]);
  useEffect(() => {
    // Another window may have changed the settings.
    const sync = () => { useStudio.getState().syncSettings().catch(() => {}); };
    window.addEventListener('focus', sync);
    return () => window.removeEventListener('focus', sync);
  }, []);
  return {
    online: online ? booted || null : false, stalled, socket, provider: provider ? String(provider) : null, clip: clip ?? null,
    processing, paused, stopping, busy, queued, control, reconnect,
  };
}
