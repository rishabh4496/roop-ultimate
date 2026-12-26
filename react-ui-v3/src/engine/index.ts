// The typed door to 1.0's engine modules (`@engine` = react-ui/src). Screens import from here, never from `@engine` directly.
// api: requests. feeds: telemetry, pipeline status, frame socket, failures, writes. legacy: pure rules. server: what each route answers.
// V3's own stores have their own files: ./studio, ./run, ./presetStore, ./useLive, ./useLibrary, ./models/*; lists are in src/state/queries.
import useQueueJs from '@engine/components/faceswap/useQueue.js';
import useRuntimeEstimateJs from '@engine/components/faceswap/useRuntimeEstimate.js';
import { notify } from '@state/notices';
import type { QueueJob, QueueSnapshot } from './legacy';
import type { JoinedFile, RuntimeEstimate } from './server';
import type { QueueJobDraft, Settings } from './types';

export * from './api';
export * from './feeds';
export * from './legacy';
export type * from './server';
export type * from './types';

/** Every action answers with the engine's new snapshot, or null when it was refused (a notice says why). */
export interface Queue {
  jobs: QueueJob[];
  running: boolean;
  paused: boolean;
  /** Id of the job in flight. */
  current: string | null;
  busy: boolean;
  pending: QueueJob[];
  finished: QueueJob[];
  retryable: QueueJob[];
  active: QueueJob[];
  refresh: () => Promise<void>;
  add: (job: QueueJobDraft) => Promise<QueueSnapshot | null>;
  addMany: (jobs: QueueJobDraft[]) => Promise<QueueSnapshot | null>;
  /** One file out of the finished jobs, in this order. */
  join: (ids: string[], name: string) => Promise<JoinedFile | null>;
  remove: (id: string) => Promise<QueueSnapshot | null>;
  clear: () => Promise<QueueSnapshot | null>;
  reorder: (ids: string[]) => Promise<QueueSnapshot | null>;
  duplicate: (id: string) => Promise<QueueSnapshot | null>;
  update: (id: string, patch: Record<string, unknown>) => Promise<QueueSnapshot | null>;
  /** Every failed or stopped job when no id is given. */
  retry: (id?: string) => Promise<QueueSnapshot | null>;
  /** Asks one job to stop at its next safe point; the others stay. */
  cancel: (id: string) => Promise<QueueSnapshot | null>;
  pause: () => Promise<QueueSnapshot | null>;
  /** After a pause. A RECOVERABLE job goes on through useRun's start(), which asks. */
  resume: () => Promise<QueueSnapshot | null>;
  /** Stops the whole batch. */
  stop: () => Promise<QueueSnapshot | null>;
}
/**
 * The batch queue: 1.0's hook, one shared snapshot from the engine. Its `start` is left out on purpose: the engine
 * refuses it (403) without a permission given now, and the hook sends none. useRun's start() asks, then runs the queue.
 */
export function useQueue(): Queue {
  return (useQueueJs as unknown as (opts: { notify: typeof notify }) => Queue)({ notify });
}

export interface EstimateInputs {
  settings: Settings;
  estFrames: number;
  /** Faces in the current preview frame: a density hint. */
  faceCount?: number;
  /** A run is in flight: no estimate is asked for. */
  processing: boolean;
  hasTargets: boolean;
  threads?: number;
}
/** `estLearned`: measured on this PC for these settings; otherwise a heuristic. Times in ms. */
export interface Estimate { calibEst: RuntimeEstimate | null; estPerFrame: number; estTotalMs: number; estLearned: boolean }
/** 1.0's hook: it sends exactly the fields the engine keys its measurements on (runtime_calib._SIG_FIELDS). */
export const useRuntimeEstimate = useRuntimeEstimateJs as unknown as (inputs: EstimateInputs) => Estimate;
