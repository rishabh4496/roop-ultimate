// Two-step commit (P5D): a destructive action is armed first, then committed only if the thing
// being committed is still the thing that was armed. Pure reducer; the clock is passed in, never read here.
import { useCallback, useEffect, useReducer } from 'react';

export const IDLE = 'IDLE';
export const ARMED = 'ARMED';
export const SUBMITTING = 'SUBMITTING';
export const ACK = 'ACK';
export const ERROR = 'ERROR';

export type TwoStepPhase = typeof IDLE | typeof ARMED | typeof SUBMITTING | typeof ACK | typeof ERROR;
export interface TwoStepState { state: TwoStepPhase; digest: string | null; armedAt: number; error: string | null; ttl?: number }
export type TwoStepAction = { type: 'arm'; digest: string; now: number; ttl?: number } | { type: 'confirm'; digest: string; now: number }
  | { type: 'cancel' } | { type: 'tick'; now: number } | { type: 'ack' } | { type: 'fail'; error?: string };

export const ARM_TIMEOUT_MS = 8000;

export const initialTwoStep: TwoStepState = { state: IDLE, digest: null, armedAt: 0, error: null };

/**
 * actions: arm {digest, now, ttl?} | confirm {digest, now} | cancel | tick {now} | ack | fail {error}.
 * confirm proceeds only if the digest equals the armed digest and the arm has not expired;
 * otherwise the arm is dropped to IDLE (stale) and nothing is committed.
 */
export function twoStepReducer(s: TwoStepState, a: TwoStepAction): TwoStepState {
  switch (a.type) {
    case 'arm':
      if (s.state === SUBMITTING) return s;
      return { state: ARMED, digest: a.digest, armedAt: a.now, error: null, ...(a.ttl ? { ttl: a.ttl } : {}) };
    case 'confirm':
      if (s.state !== ARMED) return s;
      if (a.digest !== s.digest || a.now - s.armedAt > (s.ttl || ARM_TIMEOUT_MS)) return { ...initialTwoStep };
      return { ...s, state: SUBMITTING };
    case 'cancel':
      return s.state === ARMED || s.state === ERROR ? { ...initialTwoStep } : s;
    case 'tick':
      return s.state === ARMED && a.now - s.armedAt > (s.ttl || ARM_TIMEOUT_MS) ? { ...initialTwoStep } : s;
    case 'ack':
      return s.state === SUBMITTING ? { ...s, state: ACK } : s;
    case 'fail':
      return s.state === SUBMITTING ? { ...s, state: ERROR, error: a.error || 'failed' } : s;
    default:
      return s;
  }
}

/**
 * React wrapper. `now` is injected (defaults to Date.now) and read only at event time.
 * While ARMED, an expiry timer sends `tick` so the arm clears on its own.
 */
export function useTwoStep(now = Date.now, ttl = ARM_TIMEOUT_MS) {
  const [s, dispatch] = useReducer(twoStepReducer, initialTwoStep);
  useEffect(() => {
    if (s.state !== ARMED) return undefined;
    const id = setTimeout(() => dispatch({ type: 'tick', now: now() }), ttl + 1);
    return () => clearTimeout(id);
  }, [s.state, s.armedAt, now, ttl]);
  const arm = useCallback((digest: string) => dispatch({ type: 'arm', digest, now: now(), ttl }), [now, ttl]);
  const confirm = useCallback((digest: string) => dispatch({ type: 'confirm', digest, now: now() }), [now]);
  const cancel = useCallback(() => dispatch({ type: 'cancel' }), []);
  const ack = useCallback(() => dispatch({ type: 'ack' }), []);
  const fail = useCallback((error?: string) => dispatch({ type: 'fail', error }), []);
  return { ...s, arm, confirm, cancel, ack, fail };
}
