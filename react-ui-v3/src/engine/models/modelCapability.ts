// What this machine can run, joined from what the engine says: the choices (/api/meta), the selection (settings), whether each
// choice's files are here and approved (/api/models/engines), the hash check (/api/models/integrity), the helpers, the running
// provider and the output signer. Pure, so the render check pins it without a backend. A choice the engine does not answer for is
// "unknown", never ready.

import type { ChoiceStatus, EngineFile, EngineInventory, HelperModel, IntegrityFile, ModelIntegrity, ProvenanceReceipt } from '../server';
import type { EngineMeta, Settings } from '../types';

type MetaList = 'swap_models' | 'enhancers' | 'mask_engines' | 'detector_engines' | 'recognizers' | 'lipsync_models' | 'sam2_model_sizes';
export interface CapabilityFamily { key: string; list: MetaList; title: string }
export interface ChoiceState { state: ChoiceStatus; reason: string; files: EngineFile[] }

export const CAPABILITY_FAMILIES: readonly CapabilityFamily[] = [
  { key: 'swap_model', list: 'swap_models', title: 'Swapper' },
  { key: 'selected_enhancer', list: 'enhancers', title: 'Restorer' },
  { key: 'mask_engine', list: 'mask_engines', title: 'Mask' },
  { key: 'mask_engine_2', list: 'mask_engines', title: 'Second mask' },
  { key: 'detector_engine', list: 'detector_engines', title: 'Detector' },
  { key: 'recognizer', list: 'recognizers', title: 'Render recognizer' },
  { key: 'lipsync_model', list: 'lipsync_models', title: 'Lip-sync model' },
  { key: 'sam2_model_size', list: 'sam2_model_sizes', title: 'SAM 2 size' },
];
// Used only when another choice asks for them, so they are not part of "the current setup".
const ON_DEMAND = ['lipsync_model', 'sam2_model_size'];

export const RIGHTS_TEXT: Partial<Record<string, string>> = {
  STRICT_FREE: 'licence approved', OWNER_LOCAL: 'approved by the owner, this PC only', BLOCKED: 'licence not approved',
};

/** A model file's state: the engine calls a file it may not use "missing" even when its bytes are here and verified. */
export function fileState(f: IntegrityFile): string {
  return f.status === 'missing' && f.integrity_status === 'verified' && f.admission_status === 'blocked' ? 'blocked' : f.status;
}

/** { state: 'ready' | 'unavailable' | 'unknown', reason, files } for one choice of one setting. */
export function choiceState(engines: EngineInventory | null | undefined, key: string, name: unknown): ChoiceState {
  const rows = key === 'swap_model' ? engines?.swap_engines : engines?.families?.[key === 'mask_engine_2' ? 'mask_engine' : key];
  const hit = Array.isArray(rows) ? rows.find((r) => r.name === String(name)) : null;
  return hit ? { state: hit.state, reason: hit.reason || '', files: hit.files || [] } : { state: 'unknown', reason: 'the engine does not say', files: [] };
}

export interface CapabilityInputs {
  meta?: EngineMeta; settings?: Settings; integrity?: ModelIntegrity | null; helpers?: ReadonlyArray<Pick<HelperModel, 'id' | 'title' | 'ready'>>;
  engines?: EngineInventory | null; signing?: ProvenanceReceipt | null;
}
export interface Capabilities {
  families: Array<{ key: string; title: string; selected: string | null; options: Array<ChoiceState & { name: string }> }>;
  setup: Array<ChoiceState & { key: string; title: string; name: string }>;
  providers: Array<{ name: string; active: boolean; available: boolean; selected: boolean }>;
  provider: { requested: string | null; admitted: string | null; active: string | null; reason: string; restart: boolean };
  blocked: Array<{ file: string; reason: string }>;
  helpers: Array<{ id: string; title: string; ready: boolean }>;
  checked: boolean; ready: boolean;
}
export function joinCapabilities({ meta = {}, settings = {}, integrity = null, helpers = [], engines = null, signing = null }: CapabilityInputs = {}): Capabilities {
  const blocked = (integrity?.files || [])
    .filter((f) => f.required && ['missing', 'corrupt', 'blocked'].includes(fileState(f)))
    .map((f) => ({
      file: f.file,
      reason: fileState(f) === 'blocked' ? 'on disk and verified, licence not approved' : f.error || (f.status === 'corrupt' ? 'failed hash check' : 'missing on disk'),
    }));
  const families = CAPABILITY_FAMILIES
    .filter((f) => meta[f.list]?.length)
    .map((f) => ({
      key: f.key, title: f.title, selected: settings[f.key] == null ? null : String(settings[f.key]),
      options: meta[f.list]!.map((name) => ({ name: String(name), ...choiceState(engines, f.key, name) })),
    }));
  const setup: Capabilities['setup'] = families
    .filter((f): f is typeof f & { selected: string } => !!f.selected && f.selected !== 'None' && !ON_DEMAND.includes(f.key))
    .map((f) => ({ key: f.key, title: f.title, name: f.selected, ...choiceState(engines, f.key, f.selected) }));
  if (signing) setup.push({ key: 'signing', title: 'Output signing', name: 'receipt', state: signing.status === 'ok' ? 'ready' : signing.status === 'unknown' ? 'unknown' : 'unavailable', reason: signing.reason || '', files: [] });
  const status = meta.provider_status || {};
  const providers = (meta.providers || []).map((name) => ({
    name,
    active: (meta.active_provider || status.active) === name,
    available: (meta.available_providers || []).includes(name),
    selected: settings.provider === name,
  }));
  const checked = !!integrity && integrity.phase !== 'unavailable' && !integrity.busy;
  return {
    families,
    setup,
    providers,
    provider: {
      requested: meta.requested_provider || status.requested || null, admitted: meta.admitted_provider || status.admitted || null,
      active: meta.active_provider || status.active || null, reason: meta.degradation_reason || status.degradation_reason || '',
      restart: !!settings.provider && !!(meta.requested_provider || status.requested) && settings.provider !== (meta.requested_provider || status.requested),
    },
    blocked,
    helpers: helpers.map((h) => ({ id: h.id, title: h.title, ready: !!h.ready })),
    checked,
    ready: checked && blocked.length === 0 && setup.every((s) => s.state === 'ready'),
  };
}
