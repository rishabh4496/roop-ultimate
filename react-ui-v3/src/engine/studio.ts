// The studio's state and every action that changes it - one store, so the viewport, timeline,
// cast, targets and people panels all read the same truth.
//
// Every action is a real engine call with the request shapes React UI 1.0 uses (its Face Swap
// screen is the reference for each body below). Responses that carry the target context are
// folded in by applyTargetContext - the one place those ~12 fields are read - exactly as 1.0's
// applyTargetFacesPayload does, so a capture, a select and a refresh can never disagree.
import { create } from 'zustand';
import { notify } from '@state/notices';
import { termLog } from '@state/termFeed';
import type { ViewMode, ViewTool } from '@state/contracts';
import { getJSON, isAbort, isEngineError, messageOf, postFiles, postJSON } from './api';
import { EMPTY_BLEND, nextSelectionVersion, normalizeBlend, remapSourceMappingAfterMove, remapSourceMappingAfterRemoval } from './legacy';
import { buildPreviewPayload, requestStamp, clipKeyOf, inOutOf, engineFrameFor, maskKeyOf, maskOf, automaticJobFor, buildQueueJob, needsPerson, readiness } from './payload';
import { authorizePreview, dropRefusedAuthorization, revokePreviewAuthorization } from './consent';
import { previewKey, previewIsCurrent } from './transactions';
import { recordChange, stepBack, stepForward, EMPTY_HISTORY, snapshotOf, otherSlot, isHistoryKey, pick } from './presets';
import type { HistoryEntry, SettingsHistory, SetupSlot, SlotId } from './presets';
import type { Person } from './models/people';
import type {
  BlendDiagnostics, BrushMask, ClipFx, DiagnosticFrameMeta, EngineMeta, EngineStateResponse, FaceMapping, IdentityBlend, PeopleResponse, PersonId,
  PreviewState, QueueJobDraft, Settings, SettingsPatch, SourceInfo, StudioInput, TargetContextResponse, TargetFaceInfo, TargetMedia,
} from './types';

export type DiagView = 'none' | 'mask' | 'hud';
/** An output to compare against. */
export interface StudioReference { url: string; name: string; kind: string }
export interface StagedTargets { jobs: QueueJobDraft[]; mapped: number; automatic: number; skipped: Array<{ name: string; why: string }> }
type TargetsResponse = TargetContextResponse & { targets?: TargetMedia[]; selected_target_index?: number };

export interface StudioState {
  booted: boolean;
  meta: EngineMeta | null;
  /** The whole settings object as the engine has it, plus the edits on their way. */
  settings: Settings | null;
  sources: string[];
  sourcesInfo: SourceInfo[];
  selectedSource: number;
  targets: TargetMedia[];
  selectedTarget: number;
  targetMediaId: string | null;
  targetFaces: string[];
  targetGroups: number[];
  targetNames: string[];
  targetFacesInfo: TargetFaceInfo[];
  targetPersonIds: Array<string | null>;
  targetReferenceFaceIds: Array<string | null>;
  faceMapping: FaceMapping;
  selTargetFace: number;
  selectedTargetPersonId: string | null;
  selectedReferenceFaceId: string | null;
  sceneCuts: number[];
  selectionVersion: number;
  /** The frame on screen: 1-based, inclusive. */
  frame: number;
  preview: PreviewState;
  /** Refreshes the picture even when the same target and frame are selected again. */
  previewRevision: number;
  previewMode: ViewMode;
  /** Diagnostic view over the swap; the preview asks the engine for `diagnostics` while it is on. */
  diagView: DiagView;
  /** The action in flight, for spinners. */
  busy: string;
  tool: ViewTool;
  brush: { size: number; erase: boolean };
  masks: Record<string, BrushMask>;
  clipFx: Record<string, Partial<ClipFx>>;
  identityBlend: IdentityBlend;
  blendDiag: BlendDiagnostics | null;
  reference: StudioReference | null;
  /** GET /api/settings/defaults: what a fresh install on this machine starts with. */
  settingsDefaults: Settings | null;
  /** Undo / redo of pipeline, look and output settings. */
  hist: SettingsHistory;
  slots: Record<SlotId, SetupSlot | null>;
  activeSlot: SlotId | null;

  boot: () => Promise<{ meta: EngineMeta; settings: Settings }>;
  refresh: () => Promise<EngineStateResponse>;
  applyState: (state: EngineStateResponse | null) => void;
  applyTargetContext: (response: TargetContextResponse | null) => void;
  setSetting: (key: string, value: unknown) => Promise<void> | undefined;
  setSettings: (patch: SettingsPatch, opts?: { confirm?: boolean; history?: boolean }) => Promise<void> | undefined;
  flushSettings: () => Promise<void>;
  settle: () => Promise<string[]>;
  syncSettings: () => Promise<void>;
  loadDefaults: () => Promise<Settings | null>;
  undoSettings: () => HistoryEntry | null;
  redoSettings: () => HistoryEntry | null;
  storeSlot: (id: SlotId) => void;
  recallSlot: (id: SlotId) => boolean;
  swapSlots: () => boolean;
  addSources: (files: File[] | FileList | null | undefined) => Promise<void>;
  addSourceSet: (files: File[] | FileList | null | undefined) => Promise<void>;
  frontalThumbs: () => Promise<void>;
  removeSource: (index: number) => Promise<boolean>;
  removeSources: (indices: Iterable<number>) => Promise<boolean>;
  moveSource: (from: number, to: number) => Promise<boolean>;
  selectSource: (index: number) => Promise<void>;
  clearSources: () => Promise<void>;
  addTargets: (files: File[] | FileList | null | undefined) => Promise<void>;
  addTargetPaths: (paths: string[] | null | undefined) => Promise<void>;
  selectTarget: (index: number) => Promise<void>;
  openTarget: (index: number, target: TargetMedia, wanted: () => boolean) => Promise<void>;
  stageEveryTarget: () => Promise<StagedTargets>;
  removeTarget: (index: number) => Promise<void>;
  removeTargets: (indices: Iterable<number>) => Promise<boolean>;
  setRange: (which: 'start' | 'end', frame: number) => Promise<void>;
  mapPeople: (assign: Record<string, number | null | undefined>, opts?: { mode?: string }) => void;
  captureFace: (opts?: { faceIndex?: number | null; all?: boolean }) => Promise<string | null>;
  selectPerson: (personId: PersonId, faceIndex?: number) => void;
  mapPerson: (personId: PersonId, sourceIndex: number | null | undefined) => void;
  renamePerson: (person: Person, name: string) => Promise<boolean>;
  removePerson: (person: Person) => Promise<boolean>;
  autoCapture: () => Promise<PeopleResponse | null>;
  faceBank: () => Promise<PeopleResponse | null>;
  autoGroup: () => Promise<PeopleResponse | null>;
  addAngle: (person: Person) => Promise<PeopleResponse | null>;
  findAngles: (person: Person) => Promise<PeopleResponse | null>;
  mergePerson: (from: Person | null, into: Person | null) => Promise<TargetContextResponse | null>;
  clearPeople: () => Promise<void>;
  commitContext: (patch: Record<string, unknown>) => Promise<unknown>;
  setTool: (tool: ViewTool) => void;
  setBrush: (patch: Partial<StudioState['brush']>) => void;
  applyMask: (dataUrl: string | null) => void;
  updateClipFx: (change: (fx: ClipFx) => Partial<ClipFx>, key?: string) => void;
  setIdentityBlend: (recipe: unknown) => void;
  setReference: (reference: StudioReference | null) => void;
  setFrame: (frame: number) => void;
  setPreviewMode: (mode: ViewMode) => Promise<void> | undefined;
  setDiagView: (view: string) => void;
  cancelPreview: () => void;
  requestPreview: () => Promise<void>;
}

// Setup slots A / B (a snapshot of the pipeline + look settings each): kept per browser.
const SLOTS_KEY = 'roop.v3.studio.slots';
const loadSlots = (): { slots: Record<SlotId, SetupSlot | null>; active: SlotId | null } => {
  try {
    const raw = JSON.parse(localStorage.getItem(SLOTS_KEY) || '{}') || {};
    const slot = (v: Partial<SetupSlot> | null | undefined) => (v && typeof v.settings === 'object' && v.settings && !Array.isArray(v.settings) ? { settings: pick(v.settings), ts: Number(v.ts) || 0 } : null);
    return { slots: { A: slot(raw.A), B: slot(raw.B) }, active: raw.active === 'A' || raw.active === 'B' ? raw.active : null };
  } catch { return { slots: { A: null, B: null }, active: null }; }
};
const saveSlots = (slots: Record<SlotId, SetupSlot | null>, active: SlotId) => { try { localStorage.setItem(SLOTS_KEY, JSON.stringify({ ...slots, active })); } catch { /* storage unavailable: in-memory only */ } };
const initialSlots = loadSlots();

// Per-clip tool state (roto zones, pins, scene overrides, curves), kept per browser and keyed by the
// target's media id, so a zone drawn round a microphone in one clip never rides into another's render.
const CLIP_FX_KEY = 'roop.v3.clipfx';
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === 'object' && !Array.isArray(v);
/** The saved tool state with every damaged part left out (a hand-edited or half-written value must not stop the Studio). */
export const readClipFx = (raw: string | null): Record<string, ClipFx> => {
  try {
    const clips = Object.entries(JSON.parse(raw || '{}') as Record<string, unknown>).filter((clip): clip is [string, Record<string, unknown>] => isObject(clip[1]));
    return Object.fromEntries(clips.map(([id, fx]) => [id, {
      ...fx,
      ...Object.fromEntries(['roto', 'pins', 'overrides', 'markers'].map((k) => [k, Array.isArray(fx[k]) ? fx[k] : []])),
      curves: isObject(fx.curves) ? fx.curves : {},
      audio: isObject(fx.audio) ? fx.audio : {},
    } as ClipFx]));
  } catch { return {}; }
};
const loadClipFx = () => { try { return readClipFx(localStorage.getItem(CLIP_FX_KEY)); } catch { return {}; } };
const saveClipFx = (v: StudioState['clipFx']) => { try { localStorage.setItem(CLIP_FX_KEY, JSON.stringify(v)); } catch { /* quota / private: in-memory only */ } };

const flatGroups = (groups: TargetContextResponse['target_groups']): number[] => (groups || []).map((g) => (Array.isArray(g) ? (g[0] ?? 0)
  : typeof g === 'number' ? g : parseInt(g, 10) || 0));

function contextPatch(res: TargetContextResponse | null | undefined): Partial<StudioState> {
  const p: Partial<StudioState> = {};
  if (!res || typeof res !== 'object') return p;
  if (res.target_media_id !== undefined || res.active_target_media_id !== undefined) {
    p.targetMediaId = res.target_media_id || res.active_target_media_id || null;
  }
  if (res.target_faces !== undefined) p.targetFaces = res.target_faces || [];
  if (res.target_groups !== undefined) p.targetGroups = flatGroups(res.target_groups);
  if (res.target_names !== undefined) p.targetNames = res.target_names || [];
  if (res.target_faces_info !== undefined) p.targetFacesInfo = res.target_faces_info || [];
  if (res.target_person_ids !== undefined) p.targetPersonIds = res.target_person_ids || [];
  if (res.target_reference_face_ids !== undefined) p.targetReferenceFaceIds = res.target_reference_face_ids || [];
  if (res.target_person_source_mapping !== undefined && res.target_person_source_mapping !== null) {
    p.faceMapping = res.target_person_source_mapping || {};
  } else if (res.face_mapping && !Array.isArray(res.face_mapping)) {
    p.faceMapping = res.face_mapping;
  }
  if (res.selected_target_person_id !== undefined) p.selectedTargetPersonId = res.selected_target_person_id || null;
  if (res.selected_reference_face_id !== undefined) p.selectedReferenceFaceId = res.selected_reference_face_id || null;
  if (typeof res.selected_target_face_index === 'number' && Number.isInteger(res.selected_target_face_index)) p.selTargetFace = res.selected_target_face_index;
  if (Array.isArray(res.scene_cuts)) p.sceneCuts = res.scene_cuts;
  return p;
}

/** /api/preview's answer (app/api.py preview). */
interface PreviewAnswer {
  image?: string; faces?: number[][]; person_ids?: Array<number | string | null>; kps?: number[][][]; swap_audit?: Record<string, number>;
  selection_diagnostic?: string; target_required?: boolean; message?: string; preview_diagnostics?: DiagnosticFrameMeta | null;
}

/** A mapping may hold [index] from an older context. */
const firstOf = (v: FaceMapping[string] | undefined) => (Array.isArray(v) ? v[0] : v);

const EMPTY_PREVIEW: PreviewState = { image: null, faces: [], personIds: [], frame: null, loading: false, error: null, audit: null, diagnostic: null, message: null, size: null };
const resetPreview = (s: StudioState): Pick<StudioState, 'preview' | 'previewRevision'> => ({ preview: EMPTY_PREVIEW, previewRevision: s.previewRevision + 1 });

// Until a person is picked the preview is the plain frame with its face labels, and no permission is asked for.
const previewSwaps = (s: StudioState): boolean => s.previewMode !== 'original' && s.sources.length > 0 && !needsPerson(s);

interface ImportReply { errors?: Array<{ file: string; message: string }>; unsupported?: string[]; rejected?: Array<{ path: string; why: string }> }
/** What an import did: the refused files with the engine's reasons, and how many it took. */
const reportImport = (total: number, refused: string[], what: string, where: string) => {
  const added = total - refused.length;
  if (refused.length) notify(`Not added: ${refused.join(', ')}`, 'error');
  if (added > 0) notify(`Added ${added} ${what}${added > 1 ? 's' : ''} ${where}`);
};

export const useStudio = create<StudioState>()((set, get) => ({
  booted: false,
  meta: null,
  settings: null,
  sources: [], sourcesInfo: [], selectedSource: 0,
  targets: [], selectedTarget: 0, targetMediaId: null,
  targetFaces: [], targetGroups: [], targetNames: [], targetFacesInfo: [], targetPersonIds: [],
  targetReferenceFaceIds: [], faceMapping: {}, selTargetFace: 0, selectedTargetPersonId: null,
  selectedReferenceFaceId: null, sceneCuts: [],
  selectionVersion: nextSelectionVersion(0),
  frame: 1,
  preview: EMPTY_PREVIEW,
  previewRevision: 0,
  previewMode: 'swap',
  diagView: 'none',
  busy: '',
  tool: 'pick',
  brush: { size: 28, erase: false },
  masks: {},
  clipFx: loadClipFx(),
  identityBlend: EMPTY_BLEND,
  blendDiag: null,
  reference: null,
  settingsDefaults: null,
  hist: EMPTY_HISTORY,
  slots: initialSlots.slots,
  activeSlot: initialSlots.active,

  // ── boot / refresh ─────────────────────────────────────────────────────────
  boot: async () => {
    const [meta, settings] = await Promise.all([getJSON<EngineMeta>('/api/meta'), getJSON<Settings>('/api/settings')]);
    set({ meta, settings });
    // The screen shows the engine's settings again, so an edit it never took is over.
    Object.keys(unsaved).forEach((k) => delete pendingPatch[k]);
    unsaved = {};
    // The engine's live identity blend is the state to restore (a reload must not drop it).
    getJSON<{ recipe?: unknown }>('/api/identity/blend').then((r) => { if (r?.recipe) set({ identityBlend: normalizeBlend(r.recipe) }); }).catch(() => {});
    await get().refresh();
    set({ booted: true });
    return { meta, settings };
  },
  refresh: async () => {
    const asked = latestSwitch;
    const st = await getJSON<EngineStateResponse>('/api/state');
    if (asked !== latestSwitch) return get().refresh();       // read before the clip was switched
    get().applyState(st);
    return st;
  },
  applyState: (st) => {
    if (!st) return;
    const targets = st.targets || [];
    const sel = Math.min(Math.max(0, st.selected_target_index ?? 0), Math.max(0, targets.length - 1));
    set({
      sources: st.source_faces || [],
      sourcesInfo: st.source_faces_info || [],
      selectedSource: st.selected_source_index ?? 0,
      targets,
      selectedTarget: sel,
      ...contextPatch(st),
      ...(targets[sel] && !st.target_media_id ? { targetMediaId: targets[sel].media_id || targets[sel].id || null } : {}),
    });
    if (st.desync) notify(`Source gallery out of step with the engine: ${st.desync.message || 'reload the cast'}`, 'warn');
  },
  applyTargetContext: (res) => set(contextPatch(res)),

  // ── settings ───────────────────────────────────────────────────────────────
  // Applied locally at once; saved as a debounced partial patch (POST /api/settings accepts one).
  setSetting: (key, value) => get().setSettings({ [key]: value }),
  /** `confirm` commits only after the engine accepts the patch; `history: false` skips undo history. */
  setSettings: (patch, opts = {}) => {
    const apply = (values: SettingsPatch) => {
      if (!Object.keys(values).length) return;
      set((s) => {
        const next: Partial<StudioState> = { settings: { ...s.settings, ...values } };
        if (opts.history !== false) {
          const tracked = Object.fromEntries(Object.entries(values).filter(([k]) => isHistoryKey(k)));
          const hist = recordChange(s.hist, s.settings, tracked);
          if (hist !== s.hist) next.hist = hist;
        }
        return next;
      });
    };
    if (opts.confirm) {
      flushSettings();
      const versions = Object.keys(patch).map((k) => ({ k, v: optimisticVersions.get(k) }));
      return writeSettings(patch).then(() => {
        // Do not repaint a Studio control that got another local edit while this request was pending.
        apply(Object.fromEntries(versions.filter(({ k, v }) => optimisticVersions.get(k) === v).map(({ k }) => [k, patch[k]])));
      });
    }
    const version = ++settingsVersion;
    Object.keys(patch).forEach((k) => optimisticVersions.set(k, version));
    apply(patch);
    pendingPatch = { ...pendingPatch, ...patch };
    clearTimeout(saveTimer);
    saveTimer = setTimeout(flushSettings, 450);
    return undefined;
  },
  /** Send any debounced settings edit now, and wait for every write in flight. */
  flushSettings: () => { flushSettings(); return settingsWrites; },
  /**
   * Save every pending edit, retry the ones that failed, and wait for the engine's answers.
   * Returns the settings it still does not have ([] = the engine matches the screen).
   */
  settle: async () => {
    pendingPatch = { ...unsaved, ...pendingPatch };
    flushSettings();
    await Promise.all([settingsWrites, ...contextWrites]);
    return Object.keys(unsaved);
  },
  /** Take over settings saved by another tab. An edit made here, before or during the read, wins. */
  syncSettings: async () => {
    const writes = settingsWrites;
    const version = settingsVersion;
    const edited = () => settingsVersion !== version || settingsWrites !== writes || Object.keys({ ...pendingPatch, ...unsaved }).length > 0;
    await writes;
    if (!get().settings || edited()) return;
    const settings = await getJSON<Settings>('/api/settings');
    if (isObject(settings) && !edited() && JSON.stringify(settings) !== JSON.stringify(get().settings)) set({ settings });
  },
  /** Fetch the machine's defaults once (for the "changed" markers and per-control reset). */
  loadDefaults: async () => {
    if (get().settingsDefaults || defaultsPending) return get().settingsDefaults;
    defaultsPending = true;
    try {
      const d = await getJSON<Settings>('/api/settings/defaults');
      if (d && typeof d === 'object') set({ settingsDefaults: d });
    } catch { /* offline: the markers stay hidden rather than guess */ } finally { defaultsPending = false; }
    return get().settingsDefaults;
  },
  undoSettings: () => {
    const r = stepBack(get().hist);
    if (!r) return null;
    get().setSettings(r.patch, { history: false });
    set({ hist: r.hist });
    return r.entry;
  },
  redoSettings: () => {
    const r = stepForward(get().hist);
    if (!r) return null;
    get().setSettings(r.patch, { history: false });
    set({ hist: r.hist });
    return r.entry;
  },
  /** Store the current setup in slot `id` ('A' | 'B') and make it the active one. */
  storeSlot: (id) => {
    const slots = { ...get().slots, [id]: snapshotOf(get().settings) };
    set({ slots, activeSlot: id });
    saveSlots(slots, id);
  },
  /** Apply slot `id`'s setup (one undo step) and make it the active one. */
  recallSlot: (id) => {
    const slot = get().slots[id];
    if (!slot) return false;
    get().setSettings(slot.settings);
    set({ activeSlot: id });
    saveSlots(get().slots, id);
    return true;
  },
  /** A/B: keep the setup being left in the active slot, then load the other one. */
  swapSlots: () => {
    const from = get().activeSlot;
    const to = from ? otherSlot(from) : null;
    if (!from || !to || !get().slots[to]) return false;
    const slots = { ...get().slots, [from]: snapshotOf(get().settings) };
    set({ slots });
    return get().recallSlot(to);
  },

  // ── sources (the cast) ─────────────────────────────────────────────────────
  addSources: async (picked) => {
    const files = Array.from(picked || []);      // the chooser empties its live list once this waits
    if (!files.length) return;
    set({ busy: 'sources' });
    try {
      const res = await postFiles<ImportReply>('/api/source/add', files, undefined, { timeout: 0 });
      await get().refresh();
      reportImport(files.length, [...(res?.errors || []).map((e) => `${e.file} (${e.message})`), ...(res?.unsupported || []).map((f) => `${f} (not a picture or faceset)`)], 'file', 'to the cast');
    } catch (e) { notify(messageOf(e), 'error'); } finally { set({ busy: '' }); }
  },
  /**
   * Several photos of ONE person become one multi-angle faceset (1.0's "add folder",
   * POST /api/source/add-folder), instead of one cast face per photo.
   */
  addSourceSet: async (picked) => {
    const files = Array.from(picked || []);
    if (!files.length) return;
    set({ busy: 'sources' });
    try {
      const res = await postFiles<{ error?: string; source_faces_info?: Array<{ count: number }> }>('/api/source/add-folder', files, undefined, { timeout: 0 });
      if (res?.error) throw new Error(res.error);
      await get().refresh();
      const used = res?.source_faces_info?.at(-1)?.count ?? files.length;        // photos without this person are left out
      notify(`Built one multi-angle face from ${used} of ${files.length} photo${files.length > 1 ? 's' : ''}`);
    } catch (e) { notify(messageOf(e), 'error'); } finally { set({ busy: '' }); }
  },
  /** Each multi-angle face's thumbnail becomes its most frontal photo (1.0's "Frontal thumb"). */
  frontalThumbs: async () => {
    try {
      await postJSON('/api/source/refresh_thumbs', {});
      await get().refresh();
      notify('Each multi-angle face now shows its most frontal photo', 'info');
    } catch (e) { notify(messageOf(e), 'error'); }
  },
  removeSource: (index) => get().removeSources([index]),
  /** Remove several cast faces (highest index first so the rest keep theirs); explicit person mappings follow. */
  removeSources: async (indices) => {
    const list = Array.from(new Set(indices)).filter((i) => Number.isInteger(i) && i >= 0).sort((a, b) => b - a);
    if (!list.length) return false;
    try {
      const mapping: FaceMapping = { ...get().faceMapping };
      let sel = get().selectedSource;
      for (const index of list) {
        await postJSON('/api/source/remove', { index });
        Object.keys(mapping).forEach((k) => {
          const n = Number(firstOf(mapping[k]));
          if (Number.isInteger(n) && n >= 0) mapping[k] = remapSourceMappingAfterRemoval([n], index)[0];
        });
        sel = sel === index ? 0 : sel > index ? sel - 1 : sel;
      }
      set({ faceMapping: mapping, selectedSource: sel });
      await postJSON('/api/source/select', { index: sel }).catch(() => {});
      get().commitContext({ face_mapping: mapping, target_person_source_mapping: mapping });
      await get().refresh();
      return true;
    } catch (e) { notify(messageOf(e), 'error'); await get().refresh().catch(() => {}); return false; }
  },
  /** Drag-reorder: move cast face `from` to position `to` (the engine moves one step per call). */
  moveSource: async (from, to) => {
    const n = get().sources.length;
    if (from === to || from < 0 || to < 0 || from >= n || to >= n) return false;
    try {
      const direction = to > from ? 'right' : 'left';
      for (let i = from; i !== to; i += direction === 'right' ? 1 : -1) await postJSON('/api/source/move', { index: i, direction });
      const mapping = { ...get().faceMapping };
      Object.keys(mapping).forEach((k) => {
        const v = Number(firstOf(mapping[k]));
        if (Number.isInteger(v) && v >= 0) mapping[k] = remapSourceMappingAfterMove([v], from, to)[0];
      });
      const sel = remapSourceMappingAfterMove([get().selectedSource], from, to)[0];
      set({ faceMapping: mapping, selectedSource: Math.max(0, sel) });
      await postJSON('/api/source/select', { index: Math.max(0, sel) }).catch(() => {});
      get().commitContext({ face_mapping: mapping, target_person_source_mapping: mapping });
      await get().refresh();
      return true;
    } catch (e) { notify(messageOf(e), 'error'); await get().refresh().catch(() => {}); return false; }
  },
  selectSource: async (index) => {
    set({ selectedSource: index });
    try { await postJSON('/api/source/select', { index }); } catch (e) { notify(messageOf(e), 'error'); }
  },
  clearSources: async () => {
    try { await postJSON('/api/source/clear', {}); await get().refresh(); } catch (e) { notify(messageOf(e), 'error'); }
  },

  // ── targets (media bin) ────────────────────────────────────────────────────
  addTargets: async (picked) => {
    const files = Array.from(picked || []);
    if (!files.length) return;
    set({ busy: 'targets' });
    try {
      const res = await postFiles<{ errors?: Array<{ file: string }> }>('/api/target/add', files, undefined, { timeout: 0 });
      await get().refresh();
      if (res?.errors?.length) notify(`${res.errors.length} file(s) were refused: ${res.errors.map((e) => e.file).join(', ')}`, 'warn');
      else notify(`Added ${files.length} target${files.length > 1 ? 's' : ''}`);
      set((s) => ({ frame: 1, ...resetPreview(s) }));
    } catch (e) { notify(messageOf(e), 'error'); } finally { set({ busy: '' }); }
  },
  addTargetPaths: async (paths) => {
    const list = (paths || []).map((p) => String(p).trim().replace(/^"|"$/g, '')).filter(Boolean);
    if (!list.length) return;
    set({ busy: 'targets' });
    try {
      const res = await postJSON<ImportReply>('/api/target/add_path', { paths: list }, { timeout: 0 });
      await get().refresh();
      reportImport(list.length, (res?.rejected || []).map((r) => `${r.path} (${r.why})`), 'target', 'by path');
    } catch (e) { notify(messageOf(e), 'error'); } finally { set({ busy: '' }); }
  },
  /** One switch at a time, so the engine ends on the clip chosen last; a switch overtaken by another is skipped. */
  selectTarget: (index) => {
    const t = get().targets[index];
    if (!t) return Promise.resolve();
    latestSwitch += 1;
    const mine = latestSwitch;
    targetSwitch = targetSwitch.then(() => (mine === latestSwitch ? get().openTarget(index, t, () => mine === latestSwitch) : undefined));
    return targetSwitch;
  },
  openTarget: async (index, t, wanted) => {
    const before = get();
    try {
      const res = await postJSON<TargetsResponse>('/api/target/select', {
        index, target_media_id: t.media_id || t.id, selected_target_face_index: get().selTargetFace,
      });
      if (!wanted()) return;
      const targets = res.targets || get().targets;
      const sel = res.selected_target_index ?? index;
      const idOf = (x: TargetMedia | undefined) => x?.media_id || x?.id;
      const sameClip = sel === before.selectedTarget && idOf(targets[sel]) === idOf(before.targets[sel]);
      set((s) => ({
        targets, selectedTarget: sel, ...resetPreview(s), ...contextPatch(res),
        // A late answer for the clip that was already open must not undo a move made while waiting.
        frame: sameClip && s.frame !== before.frame ? s.frame : inOutOf(targets[sel]).a,
        targetMediaId: res.target_media_id || targets[sel]?.media_id || targets[sel]?.id || null,
      }));
    } catch (e) { notify(messageOf(e), 'error'); }
  },
  /**
   * One queue job per target, each with THAT target's own cast: the engine keeps a person bank and a
   * person -> faceset mapping per target, so every target is opened as a hand switch would open it
   * (POST /api/target/select) and its job is built exactly as "Add current setup" builds it there.
   * A target whose people were never captured gets the automatic job (selected faceset, first face).
   * The old "Queue every target" sent the automatic job for EVERY target, so two facesets mapped to two
   * people collapsed into one faceset on one face. The Studio ends on the target it started on.
   * Returns { jobs, mapped, automatic, skipped: [{ name, why }] }.
   */
  stageEveryTarget: async () => {
    const start = get().selectedTarget;
    const out: StagedTargets = { jobs: [], mapped: 0, automatic: 0, skipped: [] };
    try {
      for (let i = 0; i < get().targets.length; i += 1) {
        if (get().selectedTarget !== i) await get().selectTarget(i);
        const s = get();
        const name = s.targets[i]?.name || `Target ${i + 1}`;
        if (s.selectedTarget !== i) { out.skipped.push({ name, why: 'could not be opened' }); continue; }
        if (!(s.targetPersonIds || []).length && !(s.targetGroups || []).length) {
          out.jobs.push(automaticJobFor(s, i));
          out.automatic += 1;
          continue;
        }
        const why = readiness(s);
        if (why) { out.skipped.push({ name, why }); continue; }
        out.jobs.push(buildQueueJob(s));
        out.mapped += 1;
      }
    } finally {
      if (get().selectedTarget !== start && get().targets[start]) await get().selectTarget(start);
    }
    return out;
  },
  removeTarget: async (index) => {
    const t = get().targets[index];
    try {
      await postJSON('/api/target/remove', { index, target_media_id: t?.media_id || t?.id });
      await get().refresh();
      set(resetPreview);
    } catch (e) { notify(messageOf(e), 'error'); }
  },
  /** Remove several targets (highest index first). */
  removeTargets: async (indices) => {
    const list = Array.from(new Set(indices)).filter((i) => Number.isInteger(i) && i >= 0).sort((a, b) => b - a);
    try {
      for (const index of list) {
        const t = get().targets[index];
        await postJSON('/api/target/remove', { index, target_media_id: t?.media_id || t?.id });
      }
      await get().refresh();
      set(resetPreview);
      return true;
    } catch (e) { notify(messageOf(e), 'error'); await get().refresh().catch(() => {}); return false; }
  },
  /** `frame` is the UI's frame (1-based, inclusive), which is what set_frame takes. */
  setRange: async (which, frame) => {
    try {
      const res = await postJSON<TargetsResponse>('/api/target/set_frame', { which, frame: engineFrameFor(which, frame), target_media_id: get().targetMediaId });
      if (res.targets) set({ targets: res.targets });
      termLog(`${which === 'start' ? 'in' : 'out'} = frame ${Math.round(frame)}`, 'info', 'range');
    } catch (e) { notify(messageOf(e), 'error'); }
  },

  /**
   * Map several people at once, in one engine write: `assign` is { [personId]: source index | -1 | null }
   * (null = back to automatic). `mode` also sets who gets swapped (a bulk map is only honoured by 'Selected people').
   */
  mapPeople: (assign, { mode } = {}) => {
    const next = { ...get().faceMapping };
    Object.entries(assign).forEach(([id, v]) => { if (v === null || v === undefined) delete next[id]; else next[id] = v; });
    set({ faceMapping: next });
    if (mode) get().setSetting('face_detection_mode', mode);
    get().commitContext({ face_mapping: next, target_person_source_mapping: next });
  },

  // ── target people ──────────────────────────────────────────────────────────
  /** Make face `faceIndex` on the current frame a target person (or every face: all=true). */
  captureFace: async ({ faceIndex = null, all = false } = {}) => {
    const s = get();
    try {
      const res = await postJSON<PeopleResponse>('/api/target/use_face', {
        index: s.selectedTarget, frame: s.frame, target_media_id: s.targetMediaId,
        ...(all ? { capture_all: true } : { face_index: faceIndex }),
      }, { timeout: 0 });
      if (leftClip(s.targetMediaId)) return null;
      set({ ...contextPatch(res), selTargetFace: Math.max(0, (res.target_faces || []).length - 1) });
      const people = new Set((res.target_person_ids || []).filter(Boolean));
      // As 1.0 does: one captured person previews that person; several preview all of them.
      get().setSetting('face_detection_mode', people.size > 1 ? 'Selected people' : 'Selected face');
      notify(all ? `Added ${res.count ?? people.size} target people` : `Face ${(faceIndex ?? 0) + 1} is now a target person`);
      return res.selected_target_person_id || null;
    } catch (e) { notify(messageOf(e), 'error'); return null; }
  },
  selectPerson: (personId, faceIndex) => {
    // A legacy context (person ranks, no ids) selects by face index; a current one by stable id.
    const legacy = typeof personId === 'number';
    set({ ...(legacy ? {} : { selectedTargetPersonId: personId }), ...(typeof faceIndex === 'number' && Number.isInteger(faceIndex) ? { selTargetFace: faceIndex } : {}) });
    get().commitContext(legacy ? { selected_target_face_index: faceIndex } : { selected_target_person_id: personId });
  },
  /** Who person `personId` becomes: a source index, or -1 to leave them untouched. */
  mapPerson: (personId, sourceIndex) => {
    // undefined = "automatic": the key must be REMOVED, not set to undefined - 1.0's mapPerson
    // treats any present key as an explicit choice, and an undefined one normalises to Skip.
    const next = { ...get().faceMapping };
    if (sourceIndex === undefined || sourceIndex === null) delete next[personId];
    else next[personId] = sourceIndex;
    set({ faceMapping: next });
    get().commitContext({ face_mapping: next, target_person_source_mapping: next });
  },
  /** Give person `p` (from peopleOf) a display name; '' clears it. The engine keys it by stable id. */
  renamePerson: async (p, name) => {
    const s = get();
    try {
      const res = await postJSON<TargetContextResponse>('/api/target/name', {
        target_media_id: s.targetMediaId, name: String(name || '').trim().slice(0, 40),
        ...(p.legacy ? { person: p.rank } : { target_person_id: p.id }),
      });
      if (leftClip(s.targetMediaId)) return true;
      set(contextPatch(res));
      return true;
    } catch (e) { notify(messageOf(e), 'error'); return false; }
  },
  /** Forget person `p`: every captured angle of them, highest face index first so the rest keep theirs. */
  removePerson: async (p) => {
    const mediaId = get().targetMediaId;
    const indices = [...(p.faceIndices || [p.faceIndex])].sort((a, b) => b - a);
    try {
      let res: TargetContextResponse | null = null;
      for (const face_index of indices) {
        res = await postJSON<TargetContextResponse>('/api/target/remove_face', { target_media_id: mediaId, face_index, index: face_index });
      }
      if (leftClip(mediaId)) return true;
      // The engine's own mapping wins; the mock sends none, so drop the person from ours.
      const patch = contextPatch(res);
      const next = { ...get().faceMapping };
      delete next[p.id];
      set({ ...patch, faceMapping: patch.faceMapping || next });
      notify(`Removed ${p.name}`);
      return true;
    } catch (e) { notify(messageOf(e), 'error'); await get().refresh().catch(() => {}); return false; }
  },
  // ── people tools (1.0's PersonGroups, on the same routes) ───────────────────
  /** Scan the whole clip and capture everyone from THEIR most frontal frame, replacing the people. */
  autoCapture: async () => {
    const s = get();
    set({ busy: 'people' });
    try {
      const res = await postJSON<PeopleResponse>('/api/target/auto_capture', { index: s.selectedTarget, replace: true, target_media_id: s.targetMediaId }, { timeout: 0 });
      if (leftClip(s.targetMediaId)) return null;
      set({ ...contextPatch(res), selTargetFace: 0 });
      if (!res.count) { notify(res.message || 'Auto-capture found nobody in this clip', 'warn'); return res; }
      const people = new Set((res.target_person_ids || []).filter(Boolean));
      if (people.size > 1) get().setSetting('face_detection_mode', 'Selected people');
      // `separation` predicts whether identity can work at all: two people 0.12 apart are one
      // identity to the matcher, and the failure shows up much later as wrong or missing swaps.
      const sep = res.separation;
      const quality = sep == null ? '' : sep >= 0.7 ? `, clearly distinct (${sep.toFixed(2)})` : sep >= 0.4 ? `, usable but close (${sep.toFixed(2)})` : `. WARNING: only ${sep.toFixed(2)} apart, they will be mixed up`;
      const angles = res.angles_added ? `, plus ${res.angles_added} angle${res.angles_added === 1 ? '' : 's'}` : '';
      notify(`Captured ${res.count} ${res.count === 1 ? 'person' : 'people'}${angles}${res.scanned ? ` from ${res.scanned} frames` : ''}${quality}`, sep != null && sep < 0.4 ? 'warn' : 'success');
      (res.notes || []).forEach((n) => { if (/WARNING|never clearly apart|overlap/.test(n)) notify(n, 'warn'); });
      return res;
    } catch (e) { notify(messageOf(e), 'error'); return null; } finally { set({ busy: '' }); }
  },
  /**
   * 1.0's Face Bank: scan the clip across scenes (up to 90 s), cluster every embedding into people (DBSCAN)
   * and make each cluster a target person with its best frame as the thumbnail. Replaces the people.
   */
  faceBank: async () => {
    const s = get();
    set({ busy: 'people' });
    try {
      const res = await postJSON<PeopleResponse>('/api/target/face_bank', { index: s.selectedTarget, target_media_id: s.targetMediaId, clustering_method: 'dbscan', apply: true }, { timeout: 0 });
      if (leftClip(s.targetMediaId)) return null;
      set({ ...contextPatch(res), selTargetFace: 0 });
      if (!res.count) { notify(res.message || 'Face Bank found no faces in this clip', 'warn'); return res; }
      const n = Array.isArray(res.characters) && res.characters.length ? res.characters.length : res.count;
      if (n > 1) get().setSetting('face_detection_mode', 'Selected people');
      const cuts = Number(res.scene_cuts_count) > 0 ? ` across ${Number(res.scene_cuts_count) + 1} scenes` : '';
      notify(`Face Bank found ${n} ${n === 1 ? 'person' : 'people'}${cuts}`, 'success');
      return res;
    } catch (e) { notify(messageOf(e), 'error'); return null; } finally { set({ busy: '' }); }
  },
  /** Re-group every captured face into people by embedding. */
  autoGroup: async () => {
    const mediaId = get().targetMediaId;
    set({ busy: 'people' });
    try {
      const res = await postJSON<PeopleResponse>('/api/target/autocluster', { target_media_id: mediaId }, { timeout: 0 });
      if (leftClip(mediaId)) return null;
      set(contextPatch(res));
      const n = res.people ?? new Set(((res.target_person_ids?.some(Boolean) ? res.target_person_ids : res.target_groups || []) as unknown[]).filter((x) => x !== null && x !== '')).size;
      notify(`Grouped into ${n} ${n === 1 ? 'person' : 'people'}`);
      return res;
    } catch (e) { notify(messageOf(e), 'error'); return null; } finally { set({ busy: '' }); }
  },
  /** Capture person `p` again from the frame on screen: one more angle in their bank. */
  addAngle: async (p) => {
    const s = get();
    try {
      const res = await postJSON<PeopleResponse>('/api/target/add_angle', {
        index: s.selectedTarget, frame: s.frame, target_media_id: s.targetMediaId,
        ...(p.legacy ? { person: p.rank } : { target_person_id: p.id }),
      }, { timeout: 0 });
      if (leftClip(s.targetMediaId)) return null;
      set(contextPatch(res));
      if (res?.message && !res.count && !(res.target_faces || []).length) notify(res.message, 'warn');
      else notify(`Added an angle of ${p.name} from frame ${s.frame}`);
      return res;
    } catch (e) { notify(messageOf(e), 'error'); return null; }
  },
  /** Scan the clip for person `p` at many poses and bank the new angles. */
  findAngles: async (p) => {
    const s = get();
    set({ busy: `angles:${p.id}` });
    try {
      const res = await postJSON<PeopleResponse>('/api/target/auto_angles', {
        index: s.selectedTarget, target_media_id: s.targetMediaId,
        ...(p.legacy ? { person: p.rank } : { target_person_id: p.id }),
      }, { timeout: 0 });
      if (leftClip(s.targetMediaId)) return null;
      set(contextPatch(res));
      const detail = res.scanned ? ` (scanned ${res.scanned} frames${res.bins ? `, ${res.bins} pose bins` : ''})` : '';
      if (res.count) {
        notify(`Found ${res.count} new angle${res.count === 1 ? '' : 's'} of ${p.name}${detail}`);
        // Every match takes the minimum over a person's angles, so one wrong angle speaks for all.
        if (res.review?.length) notify(`${res.review.length} of them sit far from the original capture: check ${p.name}'s angles and remove any that are not them.`, 'warn');
      } else {
        const why = Object.entries(res.rejected || {}).map(([r, c]) => `${c} ${r}`).join(', ');
        notify(`${res.message || 'No new angles found'}${detail}${why ? `; turned away: ${why}` : ''}`, 'warn');
      }
      return res;
    } catch (e) { notify(messageOf(e), 'error'); return null; } finally { set({ busy: '' }); }
  },
  /** Merge person `from` into person `into`: every captured angle of `from` becomes `into`'s. */
  mergePerson: async (from, into) => {
    const s = get();
    if (!from || !into || from.id === into.id) return null;
    const legacy = from.legacy || into.legacy;
    const body: { groups?: number[]; target_person_ids?: Array<string | null> } = legacy
      ? { groups: (s.targetGroups || []).map((g) => (g === from.id ? Number(into.id) : g)) }
      : { target_person_ids: (s.targetPersonIds || []).map((id) => (id === from.id ? String(into.id) : id)) };
    try {
      const res = await postJSON<TargetContextResponse>('/api/target/group', { target_media_id: s.targetMediaId, ...body });
      if (leftClip(s.targetMediaId)) return res;
      const patch = contextPatch(res);
      // The engine sends the regrouped context; the mock's legacy answer is the groups we sent.
      set({ ...patch, ...(legacy && !patch.targetGroups ? { targetGroups: body.groups } : {}) });
      const next = { ...get().faceMapping };
      if (Object.prototype.hasOwnProperty.call(next, from.id) && !patch.faceMapping) { delete next[from.id]; set({ faceMapping: next }); }
      notify(`Merged ${from.name} into ${into.name}`);
      return res;
    } catch (e) { notify(messageOf(e), 'error'); return null; }
  },
  clearPeople: async () => {
    const mediaId = get().targetMediaId;
    try {
      const res = await postJSON<TargetContextResponse>('/api/target/clear_faces', { target_media_id: mediaId });
      if (leftClip(mediaId)) return;
      set({ ...contextPatch(res), faceMapping: {}, selTargetFace: 0, selectedTargetPersonId: null });
    } catch (e) { notify(messageOf(e), 'error'); }
  },
  // The single write path for target-scoped identity state, with a fresh selection_version so the
  // engine drops any older write (a preview built before this click) that lands after it.
  commitContext: async (patch) => {
    const mediaId = get().targetMediaId;
    if (!mediaId) return null;
    const version = nextSelectionVersion(get().selectionVersion);
    set({ selectionVersion: version });
    const write = postJSON('/api/target/context', { target_media_id: mediaId, selection_version: version, ...patch })
      .catch((e: unknown) => { notify(messageOf(e), 'error'); return null; });
    contextWrites.add(write);
    try { return await write; } finally { contextWrites.delete(write); }
  },

  // ── tools ────────────────────────────────────────────────────────────────
  setTool: (tool) => set({ tool }),
  setBrush: (patch) => set((x) => ({ brush: { ...x.brush, ...patch } })),
  /** Commit the painted mask (a white-on-transparent PNG at frame size; the engine reads it as grayscale). */
  applyMask: (dataUrl) => {
    const x = get();
    const kps = x.preview.kps?.[x.selTargetFace] || x.preview.kps?.[0] || null;
    set({ masks: { ...x.masks, [maskKeyOf(x)]: { dataUrl: dataUrl || null, refKps: dataUrl ? kps : null, version: maskOf(x).version + 1 } } });
  },
  /** Patch the selected clip's tool state: fn(fx) -> partial fx. */
  updateClipFx: (fn, key = clipKeyOf(get())) => {
    const x = get();
    const cur = { roto: [], pins: [], overrides: [], curves: {}, markers: [], ...x.clipFx[key] };
    const next = { ...x.clipFx, [key]: { ...cur, ...fn(cur) } };
    set({ clipFx: next });
    saveClipFx(next);
  },
  setIdentityBlend: (recipe) => {
    const next = normalizeBlend(recipe);
    set({ identityBlend: next });
    clearTimeout(blendTimer);
    blendTimer = setTimeout(async () => {
      try { set({ blendDiag: await postJSON<BlendDiagnostics>('/api/identity/blend', next) }); }
      catch (e) { set({ blendDiag: { error: messageOf(e) } }); }
    }, 300);
  },
  setReference: (reference) => set({ reference }),

  // ── frame + preview ────────────────────────────────────────────────────────
  setFrame: (frame) => {
    const t = get().targets[get().selectedTarget];
    const max = Math.max(1, t?.frames || 1);
    set({ frame: Math.min(max, Math.max(1, Math.round(frame))) });
  },
  setPreviewMode: (previewMode) => {
    set({ previewMode });
    if (previewMode === 'original') {
      return revokePreviewAuthorization().catch((e: unknown) => notify(`Could not revoke preview authorization: ${messageOf(e)}`, 'warn'));
    }
    return undefined;
  },
  setDiagView: (diagView) => set({ diagView: diagView === 'mask' || diagView === 'hud' ? diagView : 'none' }),
  cancelPreview: () => {
    const ctrl = previewCtrl;
    previewCtrl = null;
    ctrl?.abort();
    if (get().preview.loading) set((s) => ({ preview: { ...s.preview, loading: false } }));
  },
  requestPreview: async () => {
    const s = get();
    if (!s.targets.length || !s.settings) return;
    previewCtrl?.abort();
    const ctrl = new AbortController();
    previewCtrl = ctrl;
    const frame = s.frame;
    const asked = previewStamp(s);
    let outdated = false;
    // True when this answer must not be shown. If only the setup moved on, nobody else asked again: ask once more.
    const dropped = () => {
      if (previewCtrl !== ctrl) return true;
      outdated = !previewIsCurrent(asked, previewStamp(get()));
      return outdated;
    };
    const swap = previewSwaps(s);
    set((x) => ({ preview: { ...x.preview, loading: true, error: null } }));
    try {
      const body = buildPreviewPayload(s, { frame, swap });
      let previewConsentId = null;
      if (swap) {
        previewConsentId = await authorizePreview(body, s);
        if (!previewConsentId) {
          if (!dropped()) {
            set((x) => ({ preview: { ...x.preview, loading: false, error: null, message: 'Preview not authorized', diagnostic: 'not_authorized' } }));
          }
          return;
        }
        if (dropped()) return;
        body.preview_consent_id = previewConsentId;
      } else {
        await revokePreviewAuthorization();
        if (dropped()) return;
      }
      // The engine records the mattes / identity decision only when asked (roop/preview_diagnostics.py).
      if (swap && s.diagView !== 'none') body.diagnostics = true;
      const res = await postJSON<PreviewAnswer | null>('/api/preview', body, { timeout: 0, signal: ctrl.signal });
      if (dropped()) return;
      lastModelToast = '';
      set({
        preview: {
          image: res?.image || null, faces: res?.faces || [], personIds: res?.person_ids || [], kps: res?.kps || [], frame,
          loading: false, error: null, audit: res?.swap_audit || null,
          diagnostic: res?.selection_diagnostic || (res?.target_required ? 'target_required' : null),
          message: res?.message || null, swapped: swap, diagnostics: res?.preview_diagnostics || null,
          from: { source: body.selected_source_name || null, model: body.swap_model || null, restorer: body.enhancer || null, mask: body.mask_engine || null, setup: s.previewRevision },
        },
      });
    } catch (e) {
      dropRefusedAuthorization(e);
      if (isAbort(e) || dropped()) return;
      const failed = isEngineError(e) ? e : null;
      // 409 render_active: the engine refuses a preview beside a running render (it would share the GPU).
      if (failed?.status === 409 && failed.body?.render_active) {
        set((x) => ({ preview: { ...x.preview, loading: false, error: null, message: 'Render in progress - the swap preview resumes when it ends' } }));
        return;
      }
      set((x) => ({ preview: { ...x.preview, loading: false, error: messageOf(e) } }));
      // A model that is not on disk is said once, not on every scrub.
      if (failed?.body?.model_missing && failed.message !== lastModelToast) {
        lastModelToast = failed.message;
        notify(failed.message, 'error');
      }
    } finally {
      if (previewCtrl === ctrl) {
        previewCtrl = null;
        if (outdated) get().requestPreview();
      }
    }
  },
}));

/** What the engine is asked to draw. */
function previewStamp(s: StudioState) {
  const swap = previewSwaps(s);
  const body = s.settings ? buildPreviewPayload(s, { frame: s.frame, swap }) : null;
  return previewKey(s, requestStamp([body, s.diagView]));
}

/** True when the clip an action ran on is no longer open: its answer describes that clip, not the one on screen. */
function leftClip(mediaId: string | null): boolean {
  if (useStudio.getState().targetMediaId === mediaId) return false;
  notify('Done on the clip you left. Open it again to see its people.', 'info');
  return true;
}

let previewCtrl: AbortController | null = null;
let lastModelToast = '';
let blendTimer: ReturnType<typeof setTimeout> | undefined;
let saveTimer: ReturnType<typeof setTimeout> | undefined;
let pendingPatch: SettingsPatch = {};
let defaultsPending = false;
let settingsVersion = 0;
const optimisticVersions = new Map<string, number>();
let settingsWrites: Promise<void> = Promise.resolve();
let unsaved: SettingsPatch = {};                       // edits the engine refused or never answered
const contextWrites = new Set<Promise<unknown>>();        // person / mapping writes in flight
let targetSwitch: Promise<void> = Promise.resolve();
let latestSwitch = 0;

const previewIdentityScopeKey = (s: StudioInput) => JSON.stringify({
  target_media_id: s.targetMediaId || null,
  target_index: s.targetMediaId ? null : (s.selectedTarget ?? 0),
  target_person_ids: s.targetPersonIds || [],
  target_groups: s.targetGroups || [],
  selected_target_person_id: s.selectedTargetPersonId || null,
  selected_reference_face_id: s.selectedReferenceFaceId || null,
  target_person_source_mapping: Object.fromEntries(Object.entries(s.faceMapping || {}).sort(([a], [b]) => a.localeCompare(b))),
  selected_source_id: s.sourcesInfo?.[s.selectedSource || 0]?.id || `memory-slot-${s.selectedSource || 0}`,
  source_ids: (s.sourcesInfo || []).map((item) => item.id || null),
  face_detection_mode: s.settings?.face_detection_mode || null,
});
let lastPreviewIdentityScope = previewIdentityScopeKey(useStudio.getState());
useStudio.subscribe((state) => {
  const next = previewIdentityScopeKey(state);
  if (next === lastPreviewIdentityScope) return;
  lastPreviewIdentityScope = next;
  revokePreviewAuthorization().catch((e: unknown) => notify(`Could not revoke preview authorization: ${messageOf(e)}`, 'warn'));
});

function writeSettings(patch: SettingsPatch): Promise<void> {
  const write = settingsWrites.then(async () => {
    await postJSON('/api/settings', patch);
    Object.keys(patch).forEach((k) => delete unsaved[k]);
    termLog(`saved ${Object.keys(patch).join(', ')}`, 'info', 'settings');
  });
  settingsWrites = write.catch(() => {});
  return write;
}

function flushSettings(): void {
  clearTimeout(saveTimer);
  const patch = pendingPatch;
  pendingPatch = {};
  if (!Object.keys(patch).length) return;
  writeSettings(patch).catch((e: unknown) => {
    // Nothing answered: keep the edit (a newer one of the same key wins) and send it on reconnect.
    const unreachable = !(isEngineError(e) && e.status);
    unsaved = { ...unsaved, ...patch };
    if (unreachable) pendingPatch = { ...patch, ...pendingPatch };
    notify(unreachable ? 'The engine is unreachable: this change is sent when it answers again' : `Saving settings failed: ${messageOf(e)}`, unreachable ? 'warn' : 'error');
  });
}

/** Selectors */
export const currentTarget = (s: Pick<StudioState, 'targets' | 'selectedTarget'>): TargetMedia | null => s.targets[s.selectedTarget] || null;
export const isVideoTarget = (t: TargetMedia | null | undefined): boolean => !!t && (t.frames || 0) > 1;
