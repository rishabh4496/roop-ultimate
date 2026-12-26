// What a saved project may do now. The engine decides whether one can go on (project_checkpoint.validate); this only reads it.
import type { ProjectSummary } from '../engine';

const STOPPED = ['PAUSED', 'INTERRUPTED', 'RECOVERABLE'];
export const wasStopped = (p: ProjectSummary): boolean => STOPPED.includes(p.state);
export const canResume = (p: ProjectSummary): boolean => p.recoverable && wasStopped(p);
/** Finished parts are only worth deleting on a render that will not use them as a finished file. */
export const canDiscard = (p: ProjectSummary): boolean => p.segments > 0 && [...STOPPED, 'FAILED'].includes(p.state);
export const whyNot = (p: ProjectSummary): string => (p.validation_errors ?? []).join('; ') || p.error || '';
