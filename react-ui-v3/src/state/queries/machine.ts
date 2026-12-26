// This PC and what is installed on it: models, TensorRT cache, storage, hardware, updates, signing, terms.
import { mutationOptions, queryOptions, useQuery, type QueryClient } from '@tanstack/react-query';
import { getJSON, postFile, postJSON } from '../../engine/api';
import { useStudio } from '../../engine/studio';
import type { EngineMeta, Settings } from '../../engine/types';
import type {
  DfmEntry, DfmLibrary, EngineInventory, FaceRadar, HardwareProfile, HelperModel, ModelCatalog, ModelIntegrity, MorphCandidate, MorphRequest, MorphSummary, ProvenanceCheck, ProvenanceReceipt, RuntimeReport, StageProfile,
  StorageDeleted, StorageReview, Terms, TrtCache, TrtCleared, UpdateCheck,
} from '../../engine/server';
import { keys } from './keys';

// ── reads ──
export const machineQueries = {
  /** The studio keeps the one copy every payload builder reads, so an answer goes there too. */
  meta: () => queryOptions({ queryKey: keys.meta, queryFn: async () => { const meta = await getJSON<EngineMeta>('/api/meta'); useStudio.setState({ meta }); return meta; } }),
  defaults: () => queryOptions({ queryKey: keys.defaults, queryFn: () => getJSON<Settings>('/api/settings/defaults'), staleTime: Infinity }),
  integrity: () => queryOptions({
    queryKey: keys.integrity,
    queryFn: () => getJSON<ModelIntegrity>('/api/models/integrity', { timeout: 6000 }),
    refetchInterval: (query) => (query.state.data?.busy ? 800 : false),
  }),
  /** Which choices this PC can run. The engine hashes its files when it starts, so an answer lasts. */
  engines: () => queryOptions({ queryKey: keys.engines, queryFn: () => getJSON<EngineInventory>('/api/models/engines', { timeout: 30000 }), staleTime: 60000 }),
  catalog: () => queryOptions({ queryKey: keys.catalog, queryFn: () => getJSON<ModelCatalog>('/api/models/catalog'), staleTime: Infinity }),
  helpers: () => queryOptions({ queryKey: keys.helpers, queryFn: async () => (await getJSON<{ helpers?: HelperModel[] }>('/api/models/helpers', { timeout: 15000 })).helpers || [] }),
  dfm: () => queryOptions({ queryKey: keys.dfm, queryFn: () => getJSON<DfmLibrary>('/api/models/dfm', { timeout: 15000 }) }),
  /** Whether this PC can sign an output. No answer is an answer here: 'unknown'. */
  provenance: () => queryOptions({
    queryKey: keys.provenance,
    queryFn: () => getJSON<ProvenanceReceipt>('/api/provenance/receipt', { timeout: 6000 })
      .catch((): ProvenanceReceipt => ({ status: 'unknown', reason: 'the engine did not say whether it can sign an output' })),
  }),
  trtCache: () => queryOptions({ queryKey: keys.trtCache, queryFn: () => getJSON<TrtCache>('/api/trt_cache', { timeout: 20000 }) }),
  /** Minutes on a full disk: read once, kept until it is asked for again, and never cancelled by leaving the screen (no signal is passed). */
  storage: () => queryOptions({ queryKey: keys.storage, queryFn: () => getJSON<StorageReview>('/api/storage', { timeout: 0 }), staleTime: Infinity, gcTime: Infinity, refetchOnWindowFocus: false, refetchOnReconnect: false }),
  hardware: () => queryOptions({ queryKey: keys.hardware, queryFn: () => getJSON<HardwareProfile>('/api/system/hardware', { timeout: 30000 }), staleTime: Infinity }),
  stageProfile: () => queryOptions({ queryKey: keys.stageProfile, queryFn: () => getJSON<StageProfile>('/api/system/profile', { timeout: 6000 }) }),
  /** The record of the last check; refreshUpdateCheck asks the network. */
  updateCheck: () => queryOptions({ queryKey: keys.update, queryFn: () => getJSON<UpdateCheck>('/api/update/check', { timeout: 60000 }), staleTime: Infinity }),
  /** The engine's own account of itself, section by section. */
  runtimeReport: () => queryOptions({ queryKey: keys.runtimeReport, queryFn: () => getJSON<RuntimeReport>('/api/runtime/state', { timeout: 15000 }) }),
  /** Tool → its models. A list this client cannot read is left out. */
  frameOps: () => queryOptions({
    queryKey: keys.frameOps, staleTime: Infinity,
    queryFn: async () => Object.fromEntries(Object.entries(await getJSON<Record<string, unknown>>('/api/extras/frame_ops')).filter((e): e is [string, string[]] => Array.isArray(e[1]) && e[1].length > 0 && e[1].every((m) => typeof m === 'string'))),
  }),
  /** `faces`: how many the builder holds, so another set is another answer. */
  faceRadar: (faces: number) => queryOptions({ queryKey: [...keys.faceRadar, faces], queryFn: () => getJSON<FaceRadar>('/api/facemgr/radar') }),
  morphCandidates: () => queryOptions({ queryKey: [...keys.morph, 'candidates'], queryFn: async () => (await getJSON<{ candidates?: MorphCandidate[] }>('/api/facemgr/morph/candidates', { timeout: 30000 })).candidates || [] }),
  morphBlend: (body: MorphRequest) => queryOptions({ queryKey: [...keys.morph, 'blend', body], queryFn: () => postJSON<MorphSummary>('/api/facemgr/morph/blend', body, { timeout: 60000 }), retry: false }),
  terms: () => queryOptions({ queryKey: keys.terms, queryFn: () => getJSON<Terms>('/api/terms', { timeout: 8000 }), staleTime: Infinity }),
};

export const useMeta = () => useQuery(machineQueries.meta());
export const useSettingsDefaults = () => useQuery(machineQueries.defaults());
export const useModelIntegrity = () => useQuery(machineQueries.integrity());
export const useEngines = () => useQuery(machineQueries.engines());
export const useModelCatalog = () => useQuery(machineQueries.catalog());
export const useHelperModels = () => useQuery(machineQueries.helpers());
export const useDfmModels = () => useQuery(machineQueries.dfm());
export const useProvenance = () => useQuery(machineQueries.provenance());
export const useTrtCache = () => useQuery(machineQueries.trtCache());
/** `enabled` false until the person asks for the scan. */
export const useStorageReview = (enabled = true) => useQuery({ ...machineQueries.storage(), enabled });
export const useHardware = () => useQuery(machineQueries.hardware());
/** `live`: a render is running and the breakdown is on screen. */
export const useStageProfile = (live = false) => useQuery({ ...machineQueries.stageProfile(), refetchInterval: live ? 2000 : false });
export const useRuntimeReport = () => useQuery(machineQueries.runtimeReport());
export const useUpdateCheck = () => useQuery(machineQueries.updateCheck());
export const useTerms = () => useQuery(machineQueries.terms());

/** Probes the machine again instead of reading what was found before. */
export const refreshHardware = (client: QueryClient) =>
  client.fetchQuery({ queryKey: keys.hardware, queryFn: () => getJSON<HardwareProfile>('/api/system/hardware?refresh=true', { timeout: 30000 }), staleTime: 0 });
/** Asks the network for a newer version. */
export const refreshUpdateCheck = (client: QueryClient) =>
  client.fetchQuery({ queryKey: keys.update, queryFn: () => getJSON<UpdateCheck>('/api/update/check?refresh=true', { timeout: 60000 }), staleTime: 0 });

// ── writes ──
export const machineWrites = {
  importDfm: mutationOptions({ mutationFn: (file: File) => postFile<DfmEntry>('/api/models/dfm/import', file, undefined, { timeout: 0 }) }),
  clearTrtCache: mutationOptions({
    mutationFn: (scope: string) => postJSON<TrtCleared>('/api/trt_cache/clear', { scope }, { timeout: 0 }),
    onSuccess: (r, _scope, _before, { client }) => { if (r?.after) client.setQueryData(keys.trtCache, r.after); },
  }),
  /** Permanent. The person confirmed it (askFirst): `confirm` is that answer. */
  deleteStorageItem: mutationOptions({
    mutationFn: (item_id: string) => postJSON<StorageDeleted>('/api/storage/delete', { item_id, confirm: true }, { timeout: 0 }),
    onSuccess: (r, _id, _before, { client }) => { if (r?.inventory) client.setQueryData(keys.storage, r.inventory); },
  }),
  verifyProvenance: mutationOptions({ mutationFn: (file_path: string) => postJSON<ProvenanceCheck>('/api/provenance/verify', { file_path }, { timeout: 120000 }) }),
  acknowledgeTerms: mutationOptions({ mutationFn: (version: string) => postJSON<{ acknowledged: boolean; version: string }>('/api/terms/acknowledge', { version, accept: true }) }),
};
