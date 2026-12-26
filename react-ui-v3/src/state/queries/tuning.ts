// What makes renders faster or fitter on this PC: benchmark, auto-tune, recognition engine, advisor, saved profiles.
import { mutationOptions, queryOptions, useQuery } from '@tanstack/react-query';
import { getJSON, postJSON } from '../../engine/api';
import { sanitizePresets } from '../../engine/presets';
import { useStudio } from '../../engine/studio';
import type { Settings } from '../../engine/types';
import type {
  AdvisorReply, BenchmarkProgress, BenchmarkPrompt, BenchmarkResult, RecognitionApplied, RecognitionCurrent, RecognitionModel, SavedProfile, SettingsApplied, TuneStatus,
} from '../../engine/server';
import { keys } from './keys';

/** The engine changed its own settings: the studio reads them again. */
const reread = async () => { await useStudio.getState().boot().catch(() => {}); };

export const tuningQueries = {
  /** The named setups in the engine's profiles.json. usePresets (engine/presetStore) is their editor and writes them. */
  profiles: () => queryOptions({ queryKey: keys.profiles, queryFn: async () => sanitizePresets((await getJSON<{ profiles?: unknown }>('/api/profiles')).profiles) }),
  benchmarkPrompt: () => queryOptions({ queryKey: keys.benchmarkPrompt, queryFn: () => getJSON<BenchmarkPrompt>('/api/benchmark/prompt') }),
  benchmarkProgress: () => queryOptions({
    queryKey: keys.benchmarkProgress,
    queryFn: async ({ client }) => {
      const before = client.getQueryData<BenchmarkProgress>(keys.benchmarkProgress);
      const now = await getJSON<BenchmarkProgress>('/api/benchmark/progress');
      // The run ended between two reads: its report is ready.
      if (before?.running && !now.running) [keys.benchmarkResult, keys.benchmarkProfiles].forEach((queryKey) => { void client.invalidateQueries({ queryKey }); });
      return now;
    },
    refetchInterval: (query) => (query.state.data?.running ? 1000 : false),
  }),
  benchmarkResult: () => queryOptions({ queryKey: keys.benchmarkResult, queryFn: () => getJSON<BenchmarkResult>('/api/benchmark/result') }),
  benchmarkProfiles: () => queryOptions({ queryKey: keys.benchmarkProfiles, queryFn: async () => (await getJSON<{ profiles?: SavedProfile[] }>('/api/benchmark/profiles?limit=20', { timeout: 15000 })).profiles || [] }),
  autotune: () => queryOptions({
    queryKey: keys.autotune,
    queryFn: async ({ client }) => {
      const before = client.getQueryData<TuneStatus>(keys.autotune);
      const now = await getJSON<TuneStatus>('/api/autotune');
      // The run that just ended wrote its winner into the settings.
      if (before && now.result?.finished !== before.result?.finished && Object.keys(now.result?.applied || {}).length > 0) await reread();
      return now;
    },
    // Also while the last run is being written down: it is over, and the engine is not ready for another yet.
    refetchInterval: ({ state: { data: st } }) => (st?.progress && (st.progress.running || (!st.ready && !st.reason)) ? 1500 : false),
  }),
  recognitionModels: () => queryOptions({ queryKey: keys.recognitionModels, queryFn: async () => (await getJSON<{ models?: RecognitionModel[] }>('/api/recognition/models')).models || [] }),
  recognitionCurrent: () => queryOptions({ queryKey: keys.recognitionCurrent, queryFn: () => getJSON<RecognitionCurrent>('/api/recognition/current') }),
};

export const useSettingsProfiles = () => useQuery(tuningQueries.profiles());
export const useBenchmarkPrompt = () => useQuery(tuningQueries.benchmarkPrompt());
export const useBenchmarkProgress = () => useQuery(tuningQueries.benchmarkProgress());
export const useBenchmarkResult = () => useQuery(tuningQueries.benchmarkResult());
export const useBenchmarkProfiles = () => useQuery(tuningQueries.benchmarkProfiles());
export const useAutotune = () => useQuery(tuningQueries.autotune());
export const useRecognitionModels = () => useQuery(tuningQueries.recognitionModels());
export const useRecognitionCurrent = () => useQuery(tuningQueries.recognitionCurrent());

type Tuned = { run_id: string; recommended_settings: Record<string, unknown> };

export const tuningWrites = {
  startBenchmark: mutationOptions({ mutationFn: (body: { faces: string; mode: string }) => postJSON<{ status: string; frames?: number }>('/api/benchmark/start', { ...body, persist: true }) }),
  cancelBenchmark: mutationOptions({ mutationFn: () => postJSON<{ status: string }>('/api/benchmark/cancel', {}) }),
  applyBenchmark: mutationOptions({ mutationFn: (body: Tuned) => postJSON<SettingsApplied>('/api/benchmark/apply', body), onSuccess: reread }),
  declineBenchmark: mutationOptions({ mutationFn: (run_id: string) => postJSON<SettingsApplied>('/api/benchmark/decline', { run_id }) }),
  revertBenchmark: mutationOptions({ mutationFn: (run_id: string) => postJSON<SettingsApplied>('/api/benchmark/revert', { run_id }), onSuccess: reread }),
  applyBenchmarkProfile: mutationOptions({ mutationFn: (body: Tuned) => postJSON<SettingsApplied>('/api/benchmark/profiles/apply', body), onSuccess: reread }),
  startAutotune: mutationOptions({ mutationFn: () => postJSON<{ status: string }>('/api/autotune/start', {}) }),
  cancelAutotune: mutationOptions({ mutationFn: () => postJSON<{ status: string }>('/api/autotune/cancel', {}) }),
  /** `status` 'nothing_to_revert' changed nothing. */
  revertAutotune: mutationOptions({ mutationFn: () => postJSON<{ status: string }>('/api/autotune/revert', {}), onSuccess: (r) => (r?.status === 'reverted' ? reread() : undefined) }),
  setRecognition: mutationOptions({
    // The engine needs an admitted local model; a cold TensorRT engine can still take minutes.
    mutationFn: (body: { model_name: string; provider: string }) => postJSON<RecognitionApplied>('/api/recognition/set', body, { timeout: 15 * 60 * 1000 }),
    onSuccess: (r, _body, _before, { client }) => { if (r?.after) client.setQueryData(keys.recognitionCurrent, r.after); },
  }),
  /** Looks at up to 12 frames of the chosen clip and proposes settings. Changes nothing. */
  advise: mutationOptions({ mutationFn: (body: { index: number; settings: Settings }) => postJSON<AdvisorReply>('/api/advisor', body, { timeout: 0 }) }),
};
