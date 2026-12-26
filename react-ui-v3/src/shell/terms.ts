// The intended-use terms (NOTICE.md): accepted once per install, and again when their text changes, because the version is a hash
// of it. The engine refuses to render without them, so this only decides what the gate shows.

export type Terms =
  | { state: 'checking' }
  | { state: 'accepted' }
  | { state: 'asking'; text: string; version: string }
  | { state: 'failed'; why: string };

/** Only a clear yes is a yes. An answer that makes no sense is a failure, not an acceptance. */
export function termsFrom(answer: unknown): Terms {
  const { acknowledged, text, version } = (answer && typeof answer === 'object' ? answer : {}) as Record<string, unknown>;
  if (acknowledged === true) return { state: 'accepted' };
  if (acknowledged === false && typeof text === 'string' && text && typeof version === 'string') return { state: 'asking', text, version };
  return { state: 'failed', why: 'The engine sent an answer without the terms in it.' };
}
