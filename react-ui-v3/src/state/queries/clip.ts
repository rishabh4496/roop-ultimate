// What the engine knows about the open clip and the running job: people along the timeline, pre-flight, LUTs, camera, tracking.
import { mutationOptions, queryOptions, useQuery } from '@tanstack/react-query';
import { getJSON, postFile, postJSON } from '../../engine/api';
import type { AudioDevice, CaptureSources, LiveStatus, Lut, PreflightReply, TimelineCatalog, TrackingReport, TrajectoryPose } from '../../engine/server';
import type { TimelineTracks } from '../../engine/types';
import { keys } from './keys';

export interface CatalogRequest { video_path: string; fps: number; min_run_length?: number; drop_frame?: boolean }
export interface PreflightRequest { max_frames: number; codec?: string; selected_enhancer?: string }

/** Dragging a slider or an in point asks once, when it stops: a query nobody reads any more is aborted. */
async function pause(signal: AbortSignal): Promise<void> {
  await new Promise((resolve) => { setTimeout(resolve, 500); });
  signal.throwIfAborted();
}

const TIMELINE_TRACKS_PATH = '/api/target/timeline_tracks';
const HEAD_POSE_PATH = '/api/trajectory/pose';

export const clipQueries = {
  /** `threshold` is the match distance; the engine uses its own when it is left out. */
  timelineTracks: (mediaId: string, threshold?: number) => queryOptions({
    queryKey: [...keys.timelineTracks, mediaId, threshold ?? null],
    queryFn: async ({ signal }) => {
      await pause(signal);
      return getJSON<TimelineTracks>(`${TIMELINE_TRACKS_PATH}?media_id=${encodeURIComponent(mediaId)}${Number(threshold) > 0 ? `&threshold=${threshold}` : ''}`, { timeout: 8000 });
    },
  }),
  timelineCatalog: (body: CatalogRequest) => queryOptions({ queryKey: [...keys.timelineCatalog, body], queryFn: () => postJSON<TimelineCatalog>('/api/timeline/catalog', body) }),
  /** The engine measures the captured faces itself, so no face size is sent. Advice only: Start is never blocked by it. */
  preflight: (body: PreflightRequest, faces?: string | number) => queryOptions({
    queryKey: [...keys.preflight, body, faces ?? null],
    queryFn: async ({ signal }) => {
      await pause(signal);
      return postJSON<PreflightReply>('/api/render/preflight', { batch_count: 1, ...body });
    },
  }),
  luts: () => queryOptions({ queryKey: keys.luts, queryFn: async () => (await getJSON<{ luts?: Lut[] }>('/api/lut/list')).luts || [] }),
  /** useLive (engine/useLive) owns the session and polls this itself; this is for a badge elsewhere. */
  liveStatus: () => queryOptions({ queryKey: keys.live, queryFn: () => getJSON<LiveStatus>('/api/livecam/status', { timeout: 4000 }) }),
  liveSources: () => queryOptions({ queryKey: keys.liveSources, queryFn: () => getJSON<CaptureSources>('/api/livecam/sources', { timeout: 20000 }) }),
  liveAudio: () => queryOptions({ queryKey: keys.liveAudio, queryFn: async () => (await getJSON<{ devices?: AudioDevice[] }>('/api/livecam/audio/devices')).devices || [] }),
  tracking: () => queryOptions({ queryKey: keys.tracking, queryFn: () => getJSON<TrackingReport>('/api/trajectory/tracking', { timeout: 6000 }) }),
  /** The heads near the frame being rendered. Asked again only when that frame has moved. */
  headPose: (frameNow: () => number) => queryOptions({
    queryKey: keys.headPose,
    queryFn: ({ client }) => {
      const frame = frameNow();
      const held = client.getQueryData<TrajectoryPose>(keys.headPose);
      return held?.available && held.requested === frame ? held : getJSON<TrajectoryPose>(`${HEAD_POSE_PATH}?frame=${frame}`, { timeout: 5000 });
    },
    refetchInterval: 500,
  }),
};

export const useTimelineTracks = (mediaId: string | null, threshold?: number) => useQuery({ ...clipQueries.timelineTracks(mediaId ?? '', threshold), enabled: !!mediaId });
export const useTimelineCatalog = (body: CatalogRequest | null) => useQuery({ ...clipQueries.timelineCatalog(body ?? { video_path: '', fps: 30 }), enabled: !!body?.video_path });
/** null = no clip. `faces`: a count or version that changes when the captured faces do, so the check runs again. */
export const usePreflight = (body: PreflightRequest | null, faces?: string | number) => useQuery({ ...clipQueries.preflight(body ?? { max_frames: 0 }, faces), enabled: !!body });
export const useLuts = () => useQuery(clipQueries.luts());
export const useLiveStatus = (everyMs: number | false = false) => useQuery({ ...clipQueries.liveStatus(), refetchInterval: everyMs });
export const useLiveSources = () => useQuery(clipQueries.liveSources());
export const useLiveAudio = () => useQuery(clipQueries.liveAudio());
/** Which tracker ran on this job, its hard stretches and the flicker lock. */
export const useTracking = (live = false) => useQuery({ ...clipQueries.tracking(), refetchInterval: live ? 4000 : false });

export const clipWrites = {
  /** `.cube` only. `size` is the cube's side. */
  uploadLut: mutationOptions({ mutationFn: (file: File) => postFile<Lut & { size: number }>('/api/lut/upload', file) }),
};
