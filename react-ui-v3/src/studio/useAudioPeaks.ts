import { useQuery } from '@tanstack/react-query';
import { getJSON, mouthClampOffset } from '../engine';
import { currentTarget, isVideoTarget, useStudio } from '../engine/studio';
import { peaksOf, peaksOnClip } from './rules';

interface Waveform { ready: boolean; state?: string; duration?: number; peaks?: string }
const BINS = '2048';
/** The engine builds a clip's peaks in the background: about a minute of asking, then it is given up. */
const TRIES = 40;

export interface ClipSound { peaks: Float32Array | null; state: 'none' | 'reading' | 'ready' | 'failed'; url: string | null; offsetMs: number }

/** The sound the render will use: the clip's own, or the file that replaces it, on the clip's time axis. */
export function useClipSound(): ClipSound {
  const target = useStudio(currentTarget);
  const mediaId = useStudio((s) => s.targetMediaId);
  const audio = useStudio((s) => s.clipFx[s.targetMediaId ?? '']?.audio);
  const path = typeof audio?.override_audio_path === 'string' ? audio.override_audio_path : '';
  const offsetMs = mouthClampOffset(audio?.audio_offset_ms);
  const wanted = isVideoTarget(target) && !!mediaId;
  const { data, error } = useQuery({
    queryKey: ['clip-sound', path || mediaId],
    queryFn: () => (path
      ? getJSON<Waveform>('/api/audio/waveform' + '?' + new URLSearchParams({ path, bins: BINS }), { timeout: 10_000 })
      : getJSON<Waveform>('/api/target/waveform' + '?' + new URLSearchParams({ media_id: mediaId ?? '', bins: BINS }), { timeout: 10_000 })),
    enabled: wanted,
    staleTime: Infinity,
    refetchInterval: (q) => (q.state.data && !q.state.data.ready && q.state.data.state !== 'none' && q.state.dataUpdateCount < TRIES ? 1500 : false),
  });
  const url = !wanted || data?.state === 'none' ? null
    : path ? '/api/audio/audition' + '?' + new URLSearchParams({ path }) : '/api/audio/audition' + '?' + new URLSearchParams({ media_id: mediaId ?? '' });
  const peaks = data?.ready ? peaksOf(data.peaks) : null;
  const seconds = (target?.frames ?? 0) / (target?.fps || 30);
  return {
    peaks: peaks && (path || offsetMs) ? peaksOnClip(peaks, data?.duration ?? 0, seconds, offsetMs / 1000) : peaks,
    state: error ? 'failed' : !wanted || data?.state === 'none' ? 'none' : data?.ready ? 'ready' : 'reading', url, offsetMs,
  };
}
