import { QueryClient } from '@tanstack/react-query';
import { isEngineError } from '../engine/api';
import { onMutation } from '../engine/feeds';
import { AFTER_RENDER, staleAfter, type QueryKey } from './queries/keys';
import { transientStore } from './transientStore';

const RETRIES = 2;

/** No answer, or the engine failed inside: it may work the next time. A refusal (4xx) and a passed deadline will not. */
export function shouldRetry(count: number, error: unknown): boolean {
  return count < RETRIES && isEngineError(error) && (error.kind === 'network' || error.status >= 500);
}

export function createQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      // The engine is on this PC: the browser being "offline" says nothing about it.
      queries: { networkMode: 'always', retry: shouldRetry },
      // A write that went unanswered may still have run, so it is never sent again on its own (see sendOnce).
      mutations: { networkMode: 'always', retry: false },
    },
  });
}

/** Marks the lists a finished write or a finished render changed. Any code that writes through api.ts is covered, 1.0's hooks included. */
export function connectInvalidation(client: QueryClient): () => void {
  const mark = (stale: readonly QueryKey[]) => stale.forEach((queryKey) => { void client.invalidateQueries({ queryKey }); });
  const offWrites = onMutation(({ path }) => mark(staleAfter(path)));
  const offRender = transientStore.subscribe((s) => s.renderActive, (active) => { if (!active) mark(AFTER_RENDER); });
  return () => { offWrites(); offRender(); };
}

export const queryClient = createQueryClient();
connectInvalidation(queryClient);
