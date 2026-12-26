// When the second step may run. Opening the question arms it on what it is about; the button in the dialog runs it only while
// that is still true. Pure: the clock is passed in.
import type { Ask } from '@state/ask';

export const ARMED_FOR = 60_000;

/** Why the armed question must not run now, in words, or null. */
export function refusal(ask: Ask, armed: { digest: string; at: number }, now: number): string | null {
  if (now - armed.at > (ask.ttl ?? ARMED_FOR)) return 'This question was open too long, so nothing was done. Close it and ask again.';
  const why = ask.blocked?.();
  if (why) return `${why} Nothing was done.`;
  if (ask.digest() !== armed.digest) return 'This changed while the question was open, so nothing was done. Close it and look again.';
  return null;
}
