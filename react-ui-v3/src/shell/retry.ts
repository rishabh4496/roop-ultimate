// Ask again on a growing wait while something is down: 3, 5, 8, 12, then every 15 seconds.
import { useCallback, useEffect, useRef, useState } from 'react';

const WAITS = [3, 5, 8, 12, 15];
export const waitSeconds = (tries: number): number => WAITS[Math.min(tries, WAITS.length - 1)];

/** Calls `attempt` on that schedule for as long as the caller is mounted. Returns the countdown and a way to try at once. */
export function useAutoRetry(attempt: () => Promise<unknown>): { seconds: number; checking: boolean; tries: number; retryNow: () => void } {
  const [{ tries, seconds }, setCount] = useState({ tries: 0, seconds: WAITS[0] });
  const [checking, setChecking] = useState(false);
  const busy = useRef(false);

  const fire = useCallback(async () => {
    if (busy.current) return;
    busy.current = true;
    setChecking(true);
    await attempt().catch(() => { /* still down: the next attempt is already counted */ });
    busy.current = false;
    setChecking(false);
    setCount((c) => ({ tries: c.tries + 1, seconds: waitSeconds(c.tries + 1) }));
  }, [attempt]);

  useEffect(() => {
    const until = Date.now() + waitSeconds(tries) * 1000;
    const timer = setInterval(() => {
      if (busy.current) return;
      const left = Math.max(0, Math.ceil((until - Date.now()) / 1000));
      if (left) setCount((c) => ({ ...c, seconds: left })); else void fire();
    }, 1000);
    return () => clearInterval(timer);
  }, [tries, fire]);

  return { seconds, checking, tries, retryNow: () => { void fire(); } };
}
