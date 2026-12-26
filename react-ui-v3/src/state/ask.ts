// The one place a question is put to the user. src/ui/TwoStepDialog.tsx draws it. Never window.confirm: an embedded browser
// answers "no" to it without showing it.
import { create } from 'zustand';

export interface Ask {
  title: string;
  facts: string[];
  verb: string;
  /** True when nothing is destroyed. */
  safe?: boolean;
  /** Milliseconds the armed state lasts. */
  ttl?: number;
  /** Read again when the button is pressed: if it changed, the question is asked again. */
  digest: () => string;
  /** Read again when the button is pressed: a reason the action cannot run now, or null. */
  blocked?: () => string | null;
  /** Throws on failure; the dialog shows the message and stays open. */
  run: () => Promise<void>;
  closed?: () => void;
  opener?: Element | null;
  /** Given by askFirst: tells this question from the next one, which can have the same title. */
  id?: number;
}

export const useAsk = create<{ ask: Ask | null }>()(() => ({ ask: null }));

let asked = 0;
export function askFirst(ask: Ask): void {
  if (!useAsk.getState().ask) useAsk.setState({ ask: { ...ask, id: (asked += 1), opener: globalThis.document?.activeElement } });
}

export function closeAsk(): void {
  const { ask } = useAsk.getState();
  useAsk.setState({ ask: null });
  ask?.closed?.();
}

const noQuestion = () => new Promise<void>((resolve) => {
  if (!useAsk.getState().ask) { resolve(); return; }
  const off = useAsk.subscribe((s) => { if (!s.ask) { off(); resolve(); } });
});

/** The same dialog as a yes/no answer, after any question already open. `stale` turns true when the question no longer matters. */
export async function confirmFirst({ title, facts = [], verb, safe = false, stale = () => false }: {
  title: string; facts?: string[]; verb: string; safe?: boolean; stale?: () => boolean;
}): Promise<boolean> {
  while (useAsk.getState().ask) await noQuestion();
  if (stale()) return false;
  return new Promise((resolve) => {
    askFirst({ title, facts, verb, safe, ttl: 86_400_000, digest: () => '', run: async () => resolve(true), closed: () => resolve(false) });
  });
}
