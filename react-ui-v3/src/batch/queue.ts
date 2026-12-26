// What the Batch screen asks before it does, and the order a move gives.
import { askFirst } from '@state/ask';
import { confirmJobs } from '../engine/consent';
import { ACTIVE_STATES, jobState, TERMINAL_STATES, type Queue, type QueueJob, type QueueState, RETRYABLE_STATES, RUNNABLE_STATES } from '../engine';
import { useStudio } from '../engine/studio';
import type { TallyState } from '../ui';

export const jobName = (job: QueueJob): string => job.label || job.target_name || `Job ${job.id}`;
export const isActive = (job: QueueJob): boolean => ACTIVE_STATES.includes(jobState(job));

export function tallyOf(state: QueueState): TallyState {
  if (state === 'COMPLETED') return 'ready';
  if (['PAUSED', 'PAUSE_REQUESTED', 'CANCEL_REQUESTED', 'INTERRUPTED', 'RECOVERABLE'].includes(state)) return 'caution';
  return state === 'FAILED' || ACTIVE_STATES.includes(state) ? 'program' : 'idle';
}

/** The queue's order with one job moved before or after another. Null when either is running: the engine keeps those in place. */
export function movedOrder(jobs: readonly QueueJob[], from: string, to: string, after: boolean): string[] | null {
  const [a, b] = [jobs.find((j) => j.id === from), jobs.find((j) => j.id === to)];
  if (!a || !b || a === b || isActive(a) || isActive(b)) return null;
  const ids = jobs.map((j) => j.id).filter((id) => id !== from);
  ids.splice(ids.indexOf(to) + (after ? 1 : 0), 0, from);
  return ids;
}
/** The nearest job above (-1) or below (1) that is not running. */
export function neighbour(jobs: readonly QueueJob[], id: string, dir: 1 | -1): QueueJob | null {
  for (let i = jobs.findIndex((j) => j.id === id) + dir; i >= 0 && i < jobs.length; i += dir) if (!isActive(jobs[i])) return jobs[i];
  return null;
}

const digest = (jobs: readonly QueueJob[]) => JSON.stringify(jobs.map((j) => [j.id, jobState(j)]));

/** `read` gives the queue as it is when the button is pressed, not when the question was put. */
export function askClear(read: () => Queue): void {
  const { jobs } = read();
  const waiting = jobs.filter((j) => !TERMINAL_STATES.includes(jobState(j))).length;
  askFirst({
    title: `Remove all ${jobs.length} jobs from the queue?`,
    facts: [waiting ? `${waiting} not rendered yet: their frozen setups are lost` : 'Every job has already ended', 'Finished videos stay in the output folder', 'This cannot be undone'],
    verb: 'Remove all',
    digest: () => digest(read().jobs),
    blocked: () => (read().running ? 'The queue is running.' : null),
    run: async () => { if (!await read().clear()) throw new Error('The engine did not clear the queue.'); },
  });
}

/** Finished jobs go at once: their file stays. A setup that has not rendered is asked about, because it is lost. */
export async function removeJobs(jobs: readonly QueueJob[], read: () => Queue, done: () => void): Promise<void> {
  const ids = new Set(jobs.map((j) => j.id));
  const now = () => read().jobs.filter((j) => ids.has(j.id));
  const run = async () => {
    for (const id of ids) if (!await read().remove(id)) throw new Error('The engine did not remove every job. The list shows what is left.');
    done();
  };
  const lost = jobs.filter((j) => jobState(j) !== 'COMPLETED').length;
  if (!lost) { await run().catch(() => {}); return; }
  askFirst({
    title: jobs.length === 1 ? `Remove “${jobName(jobs[0])}” from the queue?` : `Remove ${jobs.length} jobs from the queue?`,
    facts: [`${lost === 1 ? 'Its frozen setup is' : `${lost} frozen setups are`} lost. To render ${lost === 1 ? 'it' : 'them'} again, set ${lost === 1 ? 'it' : 'them'} up in the Studio`, 'Finished videos stay in the output folder'],
    verb: 'Remove',
    digest: () => digest(now()),
    blocked: () => (now().some(isActive) ? 'One of these jobs is running. Cancel it first.' : null),
    run,
  });
}

/** Carry on after a queue pause. The jobs still to come are the ones permission is about. */
export async function resumeQueue(q: Queue): Promise<void> {
  if (await confirmJobs('resuming the queued render(s)', [...q.active, ...q.pending], useStudio.getState())) await q.resume();
}

export const canRetry = (job: QueueJob) => RETRYABLE_STATES.includes(jobState(job));
export const canRename = (job: QueueJob) => RUNNABLE_STATES.includes(jobState(job));
