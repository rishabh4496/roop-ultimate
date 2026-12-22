// The one place a question is put to the user. ui/TwoStep.jsx draws it; nothing here uses window.confirm, which an embedded
// browser answers "no" to without showing it.
import { create } from 'zustand';

export const useAsk = create(() => ({ ask: null }));

/**
 * ask = { title, facts: [text], verb, safe?: true when nothing is destroyed, digest: () => string, blocked?: () => string | null, run: async () => void (throws on failure), closed?: () => void }.
 * `digest` and `blocked` are read again when the button is pressed, so they must read the current state.
 */
export function askFirst(ask) {
  if (!useAsk.getState().ask) useAsk.setState({ ask: { ...ask, opener: globalThis.document?.activeElement } });
}

export function closeAsk() {
  const { ask } = useAsk.getState();
  useAsk.setState({ ask: null });
  ask?.closed?.();
}

const noQuestion = () => new Promise((resolve) => {
  if (!useAsk.getState().ask) { resolve(); return; }
  const off = useAsk.subscribe((s) => { if (!s.ask) { off(); resolve(); } });
});

/** The same dialog as a yes/no answer, with no hurry, after any question already open. `stale` (optional) turns true when the question no longer matters. */
export async function confirmFirst({ title, facts = [], verb, safe = false, stale = () => false }) {
  while (useAsk.getState().ask) await noQuestion();
  if (stale()) return false;
  return new Promise((resolve) => {
    askFirst({ title, facts, verb, safe, ttl: 86_400_000, digest: () => '', run: async () => resolve(true), closed: () => resolve(false) });
  });
}

export const RESCAN = { title: 'Scan the clip and capture everyone from scratch?', facts: ['This replaces the people you already have.'], verb: 'Scan' };
