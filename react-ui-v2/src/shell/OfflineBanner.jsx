import React, { useCallback, useEffect, useRef, useState } from 'react';
import { WifiOff, RefreshCw, Loader2 } from 'lucide-react';
import { getJSON } from '@engine/api';
import { useRun } from '../engine/run';
import { useStudio } from '../engine/studio';
import { notify } from '../ui/controls';

// The engine is unreachable: say so under the top bar and keep trying, with a visible countdown
// and a "Retry now". The wait grows 3, 5, 8, 12, then 15 s between attempts.

const WAITS = [3, 5, 8, 12, 15];

/**
 * Calls `attempt()` (resolves true when the engine answered) on the back-off schedule while `active`.
 * Returns { secs, checking, tries, retryNow }: seconds until the next attempt, and a manual trigger.
 */
export function useAutoRetry(active, attempt) {
  const [secs, setSecs] = useState(WAITS[0]);
  const [checking, setChecking] = useState(false);
  const [tries, setTries] = useState(0);
  const attemptRef = useRef(attempt);
  attemptRef.current = attempt;
  const busy = useRef(false);

  const fire = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    setChecking(true);
    let ok = false;
    try { ok = !!(await attemptRef.current()); } catch { ok = false; }
    busy.current = false;
    setChecking(false);
    if (!ok) { setTries((n) => n + 1); }
  }, []);

  useEffect(() => {
    if (!active) { setTries(0); setSecs(WAITS[0]); return undefined; }
    setSecs(WAITS[Math.min(tries, WAITS.length - 1)]);
    const h = setInterval(() => setSecs((s) => (s > 0 ? s - 1 : 0)), 1000);
    return () => clearInterval(h);
  }, [active, tries]);

  useEffect(() => { if (active && secs === 0 && !busy.current) fire(); }, [active, secs, fire]);

  return { secs, checking, tries, retryNow: fire };
}

/** Under the top bar while a booted app loses the engine. */
export default function OfflineBanner() {
  const online = useRun((r) => r.online);
  const stalled = useRun((r) => r.stalled);
  const attempt = useCallback(async () => {
    await getJSON('/api/progress', { timeout: 4000 });
    useRun.setState({ online: true });
    useStudio.getState().refresh().catch(() => {});
    notify('The engine is back online', 'success');
    return true;
  }, []);
  const { secs, checking, tries, retryNow } = useAutoRetry(!online, attempt);
  // Whoever notices the engine is back (this banner or the progress poll), edits made while it was away are sent.
  const was = useRef(online);
  useEffect(() => {
    if (online && !was.current) useStudio.getState().flushSettings();
    was.current = online;
  }, [online]);
  if (online) return null;
  return (
    <div className="sh-offline" role="alert" data-testid="offline-banner">
      <WifiOff size={14} aria-hidden="true" />
      <span className="min-w-0 flex-1">
        {stalled
          ? <><b>The engine is busy.</b> Most likely it prepares a model for its first use, which can take several minutes. Leave it running: your setup is kept.</>
          : <><b>The engine is unreachable.</b> Your setup is kept; renders and previews will not run until it answers.</>}
        <span className="sh-offline-eta tnum">{checking ? ' Checking…' : ` Retrying in ${secs}s${tries ? ` (attempt ${tries + 1})` : ''}.`}</span>
      </span>
      <button type="button" className="btn btn-sm" onClick={retryNow} disabled={checking} data-testid="offline-retry">
        {checking ? <Loader2 size={13} className="animate-spin" /> : <RefreshCw size={13} />} Retry now
      </button>
    </div>
  );
}
