// What renders leave behind: outputs, history, saved projects, split renders, reviews, and the faceset library.
import { mutationOptions, queryOptions, useQuery } from '@tanstack/react-query';
import { getJSON, postJSON, sendOnce, timeoutFor } from '../../engine/api';
import { forgetAuthorizations } from '../../engine/consent';
import { useRun } from '../../engine/run';
import { useStudio } from '../../engine/studio';
import type { QueueJobDraft } from '../../engine/types';
import type {
  Ack, ExportedFile, ExportPreset, FacesetLibrary, HistoryReply, OrphansDeleted, OrphanSegments, OutputList, ProjectConsent, ProjectDetail,
  ProjectReply, ProjectSummary, QualityExceptions, QualityReport, Review, ReviewFace, ReviewPlan, SegmentGroup, SegmentRerendered, SegmentsJoined,
} from '../../engine/server';
import { segmentsActive, visibleGroups } from '../../engine/legacy';
import { keys } from './keys';

const list = <T>(value: T[] | null | undefined): T[] => (Array.isArray(value) ? value : []);

// ── reads ──
export const fileQueries = {
  facesets: () => queryOptions({
    queryKey: keys.facesets,
    queryFn: async (): Promise<FacesetLibrary> => { const r = await getJSON<FacesetLibrary>('/api/faceset/library'); return { ...r, entries: list(r?.entries), dir: r?.dir || '' }; },
  }),
  outputs: () => queryOptions({ queryKey: keys.outputs, queryFn: async (): Promise<OutputList> => { const r = await getJSON<OutputList>('/api/output'); return { ...r, files: list(r?.files) }; } }),
  exportPresets: () => queryOptions({ queryKey: keys.exportPresets, queryFn: async () => list((await getJSON<{ presets?: ExportPreset[] }>('/api/export/presets')).presets), staleTime: Infinity }),
  history: () => queryOptions({ queryKey: keys.history, queryFn: async () => list((await getJSON<HistoryReply>('/api/history', { timeout: 30000 })).entries) }),
  projects: () => queryOptions({ queryKey: keys.projects, queryFn: async () => list((await getJSON<{ projects?: ProjectSummary[] }>('/api/projects', { timeout: 30000 })).projects) }),
  project: (id: string) => queryOptions({ queryKey: keys.project(id), queryFn: () => getJSON<ProjectDetail>(`/api/projects/${encodeURIComponent(id)}`, { timeout: 30000 }) }),
  projectConsent: (id: string) => queryOptions({ queryKey: keys.projectConsent(id), queryFn: () => getJSON<ProjectConsent>(`/api/projects/${encodeURIComponent(id)}/consent`) }),
  segments: () => queryOptions({
    queryKey: keys.segments,
    queryFn: async () => visibleGroups((await getJSON<{ groups?: SegmentGroup[] }>('/api/queue/segments')).groups),
    // Quiet once nothing in a split is queued or rendering.
    refetchInterval: (query) => (segmentsActive(query.state.data) ? 2000 : false),
  }),
  orphans: () => queryOptions({ queryKey: keys.orphans, queryFn: async () => list((await getJSON<{ orphans?: OrphanSegments[] }>('/api/queue/segments/orphans', { timeout: 15000 })).orphans) }),
  reviews: () => queryOptions({ queryKey: keys.reviews, queryFn: async () => list((await getJSON<{ reviews?: Review[] }>('/api/reviews', { timeout: 30000 })).reviews) }),
  review: (id: string) => queryOptions({ queryKey: keys.review(id), queryFn: () => getJSON<Review>(`/api/reviews?id=${encodeURIComponent(id)}`, { timeout: 30000 }) }),
  reviewFaces: (id: string, frame: number) => queryOptions({
    queryKey: keys.reviewFaces(id, frame),
    queryFn: async () => list((await getJSON<{ faces?: ReviewFace[] }>(`/api/reviews/faces?id=${encodeURIComponent(id)}&frame=${frame}`, { timeout: 15000 })).faces),
  }),
  quality: () => queryOptions({ queryKey: keys.quality, queryFn: () => getJSON<QualityExceptions>('/api/quality/exceptions', { timeout: 15000 }) }),
};

export const useOutputs = () => useQuery(fileQueries.outputs());
export const useExportPresets = () => useQuery(fileQueries.exportPresets());
export const useHistory = () => useQuery(fileQueries.history());
/** A running render checkpoints its own record as it goes. */
export const useProjects = () => {
  const processing = useRun((s) => !!s.progress.processing);
  return useQuery({ ...fileQueries.projects(), refetchInterval: processing ? 4000 : false });
};
export const useProject = (id: string | null) => useQuery({ ...fileQueries.project(id ?? ''), enabled: !!id });
export const useProjectConsent = (id: string | null) => useQuery({ ...fileQueries.projectConsent(id ?? ''), enabled: !!id });
export const useSegments = () => useQuery(fileQueries.segments());
export const useOrphanSegments = () => useQuery(fileQueries.orphans());
export const useReviews = () => useQuery(fileQueries.reviews());
export const useReview = (id: string | null) => useQuery({ ...fileQueries.review(id ?? ''), enabled: !!id });
export const useReviewFaces = (id: string | null, frame: number) => useQuery({ ...fileQueries.reviewFaces(id ?? '', frame), enabled: !!id && frame > 0 });
export const useQualityExceptions = () => useQuery(fileQueries.quality());

// ── writes ──
export type ProjectAction = 'validate' | 'load' | 'resume' | 'discard' | 'consent/revoke';
export interface ProjectWrite {
  id: string;
  action: ProjectAction;
  /** The person was asked just now (confirmAuthorization). A resume the engine has no permission on record for is refused without it. */
  consent_attested?: true;
  /** consent/revoke: one record; left out = all of them. */
  record_id?: string;
}

/** The roto zones, pins, overrides, curves, markers and mouth settings a project was saved with. */
function restoreClip(res: ProjectReply): void {
  const st = useStudio.getState();
  if (res.clip_fx) {
    const { roto, pins, overrides, curves, markers, audio } = res.clip_fx;
    st.updateClipFx(() => ({ roto: roto || [], pins: pins || [], overrides: overrides || [], curves: curves || {}, markers: markers || [], audio: audio || {} }));
  }
  if (res.identity_blend) st.setIdentityBlend(res.identity_blend);
}

async function runProjectAction({ id, action, ...body }: ProjectWrite): Promise<ProjectReply> {
  const replaces = action === 'load' || action === 'resume';
  // An edit still waiting for its debounce would otherwise land on top of the project's values.
  if (replaces) await useStudio.getState().settle();
  const path = `/api/projects/${encodeURIComponent(id)}/${action}`;
  const res = await postJSON<ProjectReply>(path, body, { timeout: timeoutFor('POST', path) });
  if (action === 'consent/revoke') forgetAuthorizations();
  if (replaces) {
    // The engine replaced the media, sources and settings: re-read all of them.
    try { await useStudio.getState().boot(); }
    // Without it the clip on screen is still the old one, and the project's tools would be saved over that clip's.
    catch { throw new Error('The engine opened the project, but it could not be read back. Open it again.'); }
    // After the re-read: the clip's tools are kept by the media id the engine just gave it.
    if (action === 'load') restoreClip(res);
  }
  return res;
}

export interface ReviewRepair { id: string; revision: number; seq: number; job?: QueueJobDraft; consent_attested?: true }

export const fileWrites = {
  deleteOutput: mutationOptions({ mutationFn: (name: string) => postJSON<Ack>('/api/output/delete', { name }) }),
  exportOutput: mutationOptions({ mutationFn: (body: { source: string; preset: string }) => postJSON<ExportedFile>('/api/export/apply', body, { timeout: 0 }) }),
  /** The output folder when no path is given. */
  reveal: mutationOptions({ mutationFn: (path?: string) => postJSON<Ack>('/api/reveal', path ? { path } : {}) }),
  deleteHistory: mutationOptions({ mutationFn: (id: string) => postJSON<HistoryReply>('/api/history/delete', { id }), onSuccess: (r, _id, _before, { client }) => { client.setQueryData(keys.history, list(r?.entries)); } }),
  project: mutationOptions({ mutationFn: runProjectAction }),
  deleteOrphans: mutationOptions({
    mutationFn: (names: string[]) => postJSON<OrphansDeleted>('/api/queue/segments/orphans/delete', { names }, { timeout: 60000 }),
    onSuccess: (r, _names, _before, { client }) => { client.setQueryData(keys.orphans, list(r?.orphans)); },
  }),
  /** Ask with confirmAuthorization first: the engine refuses this without a permission given now. 1.0's own hook never sends one. */
  rerenderSegment: mutationOptions({
    mutationFn: (body: { id: string; start: boolean; consent_attested: true }) => postJSON<SegmentRerendered>('/api/queue/segments/rerender', body),
    onSuccess: (r, _body, _before, { client }) => { client.setQueryData(keys.segments, visibleGroups(r?.groups)); },
  }),
  joinSegments: mutationOptions({
    mutationFn: (group: string) => postJSON<SegmentsJoined>('/api/queue/segments/join', { group }, { timeout: 0 }),
    onSuccess: (r, _group, _before, { client }) => { client.setQueryData(keys.segments, visibleGroups(r?.groups)); },
  }),
  resolveReview: mutationOptions({
    mutationFn: (body: { id: string; revision: number; seqs: number[]; resolution: string }) => postJSON<Review>('/api/reviews/resolve', body),
    onSuccess: (r, { id }, _before, { client }) => { client.setQueryData(keys.review(id), r); },
  }),
  /** What a repair would replace and render. Starts nothing. */
  planRepair: mutationOptions({ mutationFn: (body: ReviewRepair) => postJSON<ReviewPlan>('/api/reviews/plan', body, { timeout: 120000 }) }),
  repairReview: mutationOptions({
    mutationFn: (body: ReviewRepair) => sendOnce('/api/reviews/repair', body, (b) => postJSON<ReviewPlan & { job: string; started: boolean }>('/api/reviews/repair', b, { timeout: 120000 })),
  }),
  deleteReview: mutationOptions({ mutationFn: (id: string) => postJSON<{ deleted: unknown }>('/api/reviews/delete', { id }) }),
  analyzeQuality: mutationOptions({ mutationFn: (path: string) => postJSON<QualityReport>('/api/quality/analyze', { path }, { timeout: 0 }) }),
};
