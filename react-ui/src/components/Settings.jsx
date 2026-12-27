import { useShallow } from 'zustand/react/shallow';
import React, { useEffect, useState, useCallback } from 'react';
import { useApi } from '../useApi';
import { Section, Select, Slider, Toggle, TextInput } from './ui';
import PipelineControls from './faceswap/PipelineControls';
import ThemeGallery from './ThemeGallery';
import ThemeStudio from './ThemeStudio';
import { allThemes } from '../themes';
import { fmtVal } from './settingsDiff';
import { FOCUS_SETTING_EVENT, SETTINGS_CATALOG } from './settingsCatalog';
import { TAB_LABELS, tabForSetting } from './settingsTabs';
import RuntimeSections from './RuntimeSections';
import { SETTINGS_TABS, useWorkspaceStore } from '../store/workspaceStore';
import { confirmDialog } from './confirm';
import { Icon } from '../icons';
import StorageManager from './StorageManager';
import EnvironmentHealth from './EnvironmentHealth';
import BenchmarkPanel from './BenchmarkPanel';
import TrtCachePanel from './TrtCachePanel';
import EnhancerSettings from './EnhancerSettings';
import AutoTunePanel from './AutoTunePanel';
import KeyboardShortcutsTab from './shortcuts/KeyboardShortcutsTab';
import RecognitionPanel from './RecognitionPanel';
import { mergeSelection } from './recognitionSync';
import { logFailure, reportFailure } from '../failureLog';

// A Section that participates in the settings search and the "only changed"
// filter. With either active it keeps just the controls that match (or the
// whole section when its own title matches the query), and hides itself when
// nothing is left. With neither it behaves exactly like a plain Section.
//
// It also surfaces a per-section reset, which is why it inspects `settingKey`:
// the section is the natural unit for "put this group back how it was", and
// deriving the key list from the children means it cannot fall out of step with
// the controls actually rendered.
function FilterSection({ title, icon, query, onlyModified, onResetKeys, children, ...rest }) {
  const q = (query || '').trim().toLowerCase();
  const titleMatch = !!q && title.toLowerCase().includes(q);
  const all = React.Children.toArray(children);

  const kids = all.filter((c) => {
    const pr = (c && c.props) || {};
    if (onlyModified && !pr.modified) return false;
    if (!q || titleMatch) return true;
    return [pr.label, pr.info].some((v) => typeof v === 'string' && v.toLowerCase().includes(q));
  });
  if (kids.length === 0) return null;

  // Reset offers the section's FULL key set, not just what survived filtering —
  // resetting "everything in Output" should not silently depend on what a
  // search box happens to be showing.
  // A control that groups several settings (PipelineControls) lists its changed keys in `modifiedKeys`.
  const modifiedKeys = all
    .map((c) => c?.props)
    .flatMap((pr) => (Array.isArray(pr?.modifiedKeys) ? pr.modifiedKeys
      : (pr?.modified && pr?.settingKey ? [pr.settingKey] : [])));

  const action = modifiedKeys.length > 0 && onResetKeys ? (
    <button
      type="button"
      onClick={() => onResetKeys(modifiedKeys, title)}
      title={`Reset the ${modifiedKeys.length} changed setting${modifiedKeys.length === 1 ? '' : 's'} in ${title}`}
      className="flex items-center gap-1 px-2 py-1 rounded-lg text-nano font-bold tracking-wide text-muted hover:text-accent bg-white/[0.04] hover:bg-[var(--accent)]/12 border border-white/10 hover:border-[var(--accent)]/30 apple-transition"
    >
      <Icon.reset size={10} />
      {modifiedKeys.length}
    </button>
  ) : null;

  return <Section title={title} icon={icon} action={action} className="break-inside-avoid mb-4" {...rest}>{kids}</Section>;
}

export default function Settings({ meta, settings, setSettings, notify, progress }) {
  const { postJSON, getJSON } = useApi();
  const m = meta || {};
  const p = settings || {};

  const requestedProvider = (p.provider || m.requested_provider || 'cuda').toLowerCase();
  const activeProvider = (p.provider_active || m.active_provider || requestedProvider).toLowerCase();
  const admittedProvider = (p.provider_admitted || m.admitted_provider || requestedProvider).toLowerCase();
  const availableProviders = (m.available_providers || m.providers || []).map((x) =>
    (typeof x === 'object' && x !== null ? x.value : x).toLowerCase()
  );

  const isTrtRequested = requestedProvider === 'tensorrt';
  const isTrtActive = activeProvider === 'tensorrt';
  const isTrtAvailable = Boolean(m.tensorrt_available || availableProviders.includes('tensorrt'));
  // VRAM tier controls safe contexts, pools, and streams. It is not a
  // TensorRT admission rule. A capable 6GB RTX card must not be presented as
  // policy-blocked when the provider is installed and usable.
  const isTrtAllowed = true;
  const isTrtDegraded = isTrtRequested && !isTrtActive;
  const isCudaActive = activeProvider === 'cuda';

  const trtFailureReason =
    p.degradation_reason ||
    m.degradation_reason ||
    m.provider_status?.degradation_reason ||
    (isTrtDegraded
      ? `TensorRT failed to initialize; session fell back to ${activeProvider.toUpperCase()}`
      : '');

  const set = (k, v) => setSettings((s) => ({ ...s, [k]: v }));
  // Theme edits change several keys at once (picking a theme also clears the
  // system pairing), and they must land in ONE state update — two sequential
  // `set` calls would each build off the same stale snapshot and the second
  // would drop the first. They also post immediately rather than waiting for
  // the 500ms autosave, because a theme change is the kind of thing a user
  // verifies by reloading.
  const setMany = useCallback((patch) => {
    setSettings((s) => ({ ...s, ...patch }));
    postJSON('/api/settings', patch).catch(logFailure('Saving settings'));
  }, [setSettings, postJSON]);
  const [query, setQuery] = useState('');

  const showTrtSettings =
    isTrtRequested ||
    isTrtActive ||
    !!(query && (query.toLowerCase().includes('tensor') || query.toLowerCase().includes('precis')));
  const [studio, setStudio] = useState({ open: false, initial: null });

  // ── Drift from defaults ──────────────────────────────────────────────────
  // With this many knobs — three pool sizes, encoder presets, NVDEC, detector
  // thresholds — the useful question after an evening of tuning is "what have I
  // actually changed?", and nothing answered it. The backend reports what a
  // fresh install would hold (see /api/settings/defaults, which instantiates
  // Settings against a path that does not exist rather than duplicating the
  // table), so the comparison cannot drift from the real defaults.
  //
  // An older backend has no such route; `defaults` then stays null and every
  // marker, chip and reset below simply does not render.
  const [defaults, setDefaults] = useState(null);
  const [onlyModified, setOnlyModified] = useState(false);
  // The open tab lives in the workspace store so the palette and the telemetry
  // popover can open one (e.g. Runtime Diagnostics) and it survives a reload.
  const { tab, setTab } = useWorkspaceStore(
    useShallow((st) => ({ tab: st.settingsTab, setTab: st.setSettingsTab }))
  );
  // A search or the changed-only filter looks across ALL tabs: a result hidden on
  // another tab would read as "no such setting".
  const flat = query.trim() !== '' || onlyModified;
  const show = (id) => flat || tab === id;

  useEffect(() => {
    let live = true;
    getJSON('/api/settings/defaults')
      .then((d) => { if (live) setDefaults(d && typeof d === 'object' ? d : null); })
      .catch(logFailure('Loading the setting defaults', { toast: false }));  // pre-restart backend — markers stay off
    return () => { live = false; };
  }, [getJSON]);

  // fmtVal normalises the comparison the same way the run-history diff does, so
  // 14 and "14" — which YAML and a number input disagree about — do not read as
  // a change. Non-primitives (custom_themes) are never marked.
  const isModified = (k) => {
    if (!defaults || !(k in defaults)) return false;
    const cur = p[k];
    if (cur !== null && !['string', 'number', 'boolean'].includes(typeof cur)) return false;
    return fmtVal(cur) !== fmtVal(defaults[k]);
  };

  const resetKeys = (keys, what) => {
    if (!defaults) return;
    const patch = {};
    keys.forEach((k) => { if (k in defaults) patch[k] = defaults[k]; });
    if (Object.keys(patch).length === 0) return;
    setMany(patch);
    notify(`Reset ${what || `${Object.keys(patch).length} setting(s)`} to default`, 'info');
  };

  // Everything a control binds to, in one place, so `bind` can hand a control
  // its value, its change handler, its modified marker and its reset together —
  // and so the key is present on the element for FilterSection to collect.
  const bind = (k, fallback) => ({
    settingKey: k,
    value: p[k] ?? (defaults ? defaults[k] : fallback) ?? fallback,
    onChange: (v) => set(k, v),
    modified: isModified(k),
    onReset: () => resetKeys([k]),
  });
  const bindToggle = (k) => ({
    settingKey: k,
    checked: !!p[k],
    onChange: (v) => set(k, v),
    modified: isModified(k),
    onReset: () => resetKeys([k]),
  });

  // The 3-stage pipeline controls (PipelineControls.jsx) are shared with the Face Swap tab. They take only the marker
  // fields of these (settingKey / modified / onReset); what each control reads and writes is the component's own.
  // Written as literal bind('<key>') calls because test_ui_settings_catalog.py reads the panel's keys from them.
  const pipelineBind = {
    swap_model: bind('swap_model', 'realswap'),
    selected_enhancer: bind('selected_enhancer', 'UltraMax'),
    auto_bypass_restorer_native_swap: bindToggle('auto_bypass_restorer_native_swap'),
    prepass_detect_interval: bind('prepass_detect_interval', 1),
    temporal_smart_skip: bindToggle('temporal_smart_skip'),
  };
  const pipelineModified = Object.values(pipelineBind).filter((b) => b.modified).map((b) => b.settingKey);

  const modifiedCount = defaults
    ? Object.keys(defaults).filter((k) => isModified(k)).length
    : 0;

  // ── Jump to a setting from the command palette ───────────────────────────
  // The palette can name any setting; landing on this tab is only half the job,
  // since the panel is four dense columns and the control you asked for may be
  // anywhere in them. So clear any active filter (the target might be hidden by
  // it), scroll to the control and flash it.
  //
  // rAF-after-state: the filters above have to re-render before the element
  // exists to scroll to. A second frame is enough because clearing a filter
  // only ever ADDS rows.
  useEffect(() => {
    const onFocusSetting = (e) => {
      const key = e.detail?.key;
      if (!key) return;
      setQuery('');
      setOnlyModified(false);
      // The control may be on a tab that is not showing; open its tab first.
      setTab(tabForSetting(key, SETTINGS_CATALOG.find((c) => c.key === key)?.section));
      requestAnimationFrame(() => requestAnimationFrame(() => {
        const el = document.querySelector(`[data-setting="${CSS.escape(key)}"]`);
        if (!el) return;
        el.scrollIntoView({ block: 'center', behavior: 'smooth' });
        el.classList.add('setting-flash');
        // Focus the control itself, not its wrapper, so the keyboard lands
        // where the eye does. The checkbox behind a Toggle is sr-only but
        // focusable, which is exactly what we want here.
        el.querySelector('input, select, textarea, button')?.focus?.({ preventScroll: true });
        setTimeout(() => el.classList.remove('setting-flash'), 1600);
      }));
    };
    window.addEventListener(FOCUS_SETTING_EVENT, onFocusSetting);
    return () => window.removeEventListener(FOCUS_SETTING_EVENT, onFocusSetting);
  }, [setTab]);

  const customThemes = Array.isArray(p.custom_themes) ? p.custom_themes : [];
  const darkNames = allThemes(customThemes).filter((t) => t.mode !== 'light').map((t) => t.name);
  const lightNames = allThemes(customThemes).filter((t) => t.mode === 'light').map((t) => t.name);

  // Saving a theme replaces the entry with the same name when editing (the
  // name may itself have changed, hence `prevName`), otherwise appends.
  const saveTheme = (recipe, prevName) => {
    const next = prevName
      ? customThemes.map((t) => (t.name === prevName ? recipe : t))
      : [...customThemes, recipe];
    setMany({
      custom_themes: next,
      selected_theme: recipe.name,
      theme_follow_system: false,
    });
    setStudio({ open: false, initial: null });
    notify(prevName ? `Theme “${recipe.name}” updated` : `Theme “${recipe.name}” created`);
  };

  const deleteTheme = (name) => {
    const next = customThemes.filter((t) => t.name !== name);
    const patch = { custom_themes: next };
    // Deleting the theme you are wearing (or half of the system pair) would
    // leave a dangling name that resolves to the default anyway — make that
    // explicit rather than leaving stale state in the config.
    if (p.selected_theme === name) patch.selected_theme = 'Default';
    if (p.theme_dark === name) patch.theme_dark = 'Default';
    if (p.theme_light === name) patch.theme_light = 'Glass Light';
    setMany(patch);
    setStudio({ open: false, initial: null });
    notify(`Theme “${name}” deleted`, 'info');
  };

  const apply = async () => {
    try {
      await postJSON('/api/settings', p);
      notify('Settings applied');
    } catch (e) { notify(e.message, 'error'); }
  };

  const cleanTemp = async () => {
    try { await postJSON('/api/source/clear', {}); await postJSON('/api/target/clear', {}); notify('Cleared loaded media'); }
    catch (e) { notify(e.message, 'error'); }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center gap-3">
        <div className="relative flex-1 min-w-[16rem] max-w-md">
          <span className="absolute left-3 top-1/2 -translate-y-1/2 text-muted pointer-events-none"><Icon.search size={14} /></span>
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search settings… (e.g. thread, nvenc, codec)"
            aria-label="Search settings"
            className="w-full pl-9 pr-3 py-2.5 rounded-xl glass-input text-white text-compact focus:outline-none placeholder:text-white/25"
          />
        </div>

        {/* Only meaningful once something HAS drifted, so it stays out of the
            way on a stock install rather than sitting there reading "0". */}
        {modifiedCount > 0 && (
          <>
            <button
              type="button"
              onClick={() => setOnlyModified((v) => !v)}
              aria-pressed={onlyModified}
              title={onlyModified ? 'Show all settings' : 'Show only settings you have changed'}
              className={`flex items-center gap-1.5 px-3 py-2 rounded-xl text-mini font-semibold border apple-transition ${
                onlyModified
                  ? 'bg-[var(--accent)]/15 border-[var(--accent)]/40 text-accent'
                  : 'bg-white/[0.04] border-white/10 text-white/55 hover:text-white hover:border-white/20'
              }`}
            >
              <span className="h-1.5 w-1.5 rounded-full bg-[var(--accent)]" />
              {modifiedCount} changed
            </button>
            <button
              type="button"
              onClick={async () => {
                if (await confirmDialog({
                  title: 'Reset all settings?',
                  message: `Put all ${modifiedCount} changed settings back to their defaults. Your themes and loaded media are not affected.`,
                  confirmLabel: 'Reset all',
                  danger: true,
                })) {
                  resetKeys(Object.keys(defaults).filter((k) => isModified(k)), 'all settings');
                  setOnlyModified(false);
                }
              }}
              title="Reset every changed setting to its default"
              className="flex items-center gap-1.5 px-3 py-2 rounded-xl text-mini font-semibold bg-white/[0.04] border border-white/10 text-white/55 hover:text-white hover:border-white/20 apple-transition"
            >
              <Icon.reset size={12} /> Reset all
            </button>
          </>
        )}
      </div>
      <div role="tablist" aria-label="Settings sections" className="flex flex-wrap gap-1 rounded-xl border border-white/10 bg-black/25 p-1">
        {SETTINGS_TABS.map((id) => (
          <button
            key={id}
            id={`settings-tab-${id}`}
            type="button"
            role="tab"
            aria-selected={tab === id}
            aria-controls="settings-panel"
            tabIndex={tab === id ? 0 : -1}
            onClick={() => setTab(id)}
            onKeyDown={(e) => {
              const i = SETTINGS_TABS.indexOf(id);
              const to = { ArrowRight: (i + 1) % SETTINGS_TABS.length, ArrowLeft: (i - 1 + SETTINGS_TABS.length) % SETTINGS_TABS.length, Home: 0, End: SETTINGS_TABS.length - 1 }[e.key];
              if (to === undefined) return;
              e.preventDefault();
              setTab(SETTINGS_TABS[to]);
              document.getElementById(`settings-tab-${SETTINGS_TABS[to]}`)?.focus();
            }}
            className={`rounded-lg px-3 py-2 text-mini font-semibold transition-colors ${
              tab === id && !flat ? 'bg-[var(--accent)]/20 text-white shadow-[inset_0_0_0_1px_color-mix(in_srgb,var(--accent)_45%,transparent)]' : 'text-muted hover:bg-white/[0.06] hover:text-white/90'
            }`}
          >
            {TAB_LABELS[id]}
          </button>
        ))}
      </div>
      {flat && (
        <p className="-mt-3 text-mini text-muted">Showing matches from every section while a search or the changed-only filter is on.</p>
      )}

      <div id="settings-panel" role="tabpanel" aria-labelledby={`settings-tab-${tab}`} className="space-y-4">
        {show('providers') && (
          <>
            <div className="columns-1 md:columns-2 xl:columns-3 4xl:columns-4 gap-4 [column-fill:_balance]">
          <FilterSection title="Execution Providers & TensorRT Engines" icon={Icon.cpu} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
          {/* ── GPU Acceleration & Full Potential Suite ── */}
          <div className="rounded-2xl border border-white/10 bg-gradient-to-br from-emerald-500/[0.08] via-black/40 to-cyan-500/[0.05] p-4 space-y-3 shadow-lg">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2.5">
                <span className="flex h-8 w-8 items-center justify-center rounded-xl bg-emerald-500/20 text-emerald-400 border border-emerald-500/30 shadow-inner">
                  <Icon.cpu size={18} />
                </span>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-bold text-white">GPU Full Potential Suite</span>
                    <span className="rounded-full px-2 py-0.5 text-nano font-bold uppercase tracking-wider bg-emerald-500/20 text-emerald-300 border border-emerald-500/40">
                      {isTrtActive && p.perf_nvdec !== 'off' && p.perf_batch_swap !== 'off' ? '🚀 Max Turbo Active' : isTrtDegraded ? `⚠️ TensorRT Inactive (Active: ${activeProvider.toUpperCase()})` : isCudaActive ? '⚡ CUDA Active' : '⚡ Hardware Acceleration'}
                    </span>
                  </div>
                  <span className="text-nano text-white/50">Maximize TensorRT, NVDEC decoding, NVENC encoding & cross-frame batching</span>
                </div>
              </div>
            </div>

            {/* Quick Profile Presets */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-1">
              <button
                type="button"
                onClick={() => {
                  setMany({
                    provider: 'tensorrt',
                    trt_precision: 'mixed',
                    perf_nvdec: 'on',
                    perf_batch_swap: 'on',
                    output_video_codec: 'hevc_nvenc',
                    perf_encoder_preset: 'p5',
                    perf_trt_pool: '2',
                    perf_detmask_pool: '2',
                    perf_detector_pool: '2',
                    perf_expr_pool: 'auto',
                    auto_thread_selection: true,
                    process_priority: 'high',
                    force_cpu: false,
                  });
                  notify('🚀 Full GPU Potential (Max Turbo) activated! TensorRT mixed precision, NVDEC, NVENC & Batch Swap enabled.', 'success');
                }}
                className={`flex flex-col items-start p-2.5 rounded-xl border text-left transition-all ${
                  p.provider === 'tensorrt' && p.perf_nvdec === 'on' && p.perf_batch_swap === 'on'
                    ? 'bg-emerald-500/20 border-emerald-500/50 shadow-md ring-1 ring-emerald-500/30'
                    : 'bg-white/[0.03] border-white/10 hover:bg-white/[0.06] text-white/70 hover:text-white'
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-bold text-emerald-400">
                  <span>🚀</span>
                  <span>Max GPU Turbo</span>
                </div>
                <span className="text-nano text-white/50 mt-0.5">Full GPU saturation · TensorRT + NVDEC + NVENC</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  setMany({
                    provider: 'tensorrt',
                    trt_precision: 'mixed',
                    perf_nvdec: 'auto',
                    perf_batch_swap: 'on',
                    output_video_codec: 'hevc_nvenc',
                    perf_encoder_preset: 'p5',
                    perf_trt_pool: 'auto',
                    perf_detmask_pool: 'auto',
                    perf_detector_pool: 'auto',
                    perf_expr_pool: 'auto',
                    auto_thread_selection: true,
                    process_priority: 'above_normal',
                    force_cpu: false,
                  });
                  notify('⚖️ Balanced GPU Mode activated.', 'info');
                }}
                className={`flex flex-col items-start p-2.5 rounded-xl border text-left transition-all ${
                  p.provider === 'tensorrt' && p.perf_nvdec === 'auto'
                    ? 'bg-blue-500/20 border-blue-500/50 shadow-md ring-1 ring-blue-500/30'
                    : 'bg-white/[0.03] border-white/10 hover:bg-white/[0.06] text-white/70 hover:text-white'
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-bold text-blue-400">
                  <span>⚖️</span>
                  <span>Balanced</span>
                </div>
                <span className="text-nano text-white/50 mt-0.5">Optimized for stability & desktop multitasking</span>
              </button>

              <button
                type="button"
                onClick={() => {
                  setMany({
                    provider: 'cuda',
                    perf_nvdec: 'off',
                    perf_batch_swap: 'off',
                    perf_trt_pool: 'auto',
                    perf_detmask_pool: 'auto',
                    perf_detector_pool: 'auto',
                    perf_expr_pool: 'auto',
                    auto_thread_selection: false,
                    max_threads: 3,
                    process_priority: 'normal',
                    force_cpu: false,
                  });
                  notify('🔋 Low VRAM / Power Saver mode activated.', 'info');
                }}
                className={`flex flex-col items-start p-2.5 rounded-xl border text-left transition-all ${
                  p.provider === 'cuda' && p.perf_nvdec === 'off'
                    ? 'bg-amber-500/20 border-amber-500/50 shadow-md ring-1 ring-amber-500/30'
                    : 'bg-white/[0.03] border-white/10 hover:bg-white/[0.06] text-white/70 hover:text-white'
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-bold text-amber-400">
                  <span>🔋</span>
                  <span>Low VRAM</span>
                </div>
                <span className="text-nano text-white/50 mt-0.5">Conservative memory for cards &lt;7GB</span>
              </button>
            </div>

            {/* Hardware Pipeline Feature Badges */}
            <div className="flex flex-wrap gap-1.5 pt-1">
              <span
                className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-nano font-semibold border ${
                  isTrtActive
                    ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300'
                    : isTrtDegraded
                    ? 'bg-amber-500/15 border-amber-500/30 text-amber-300'
                    : 'bg-white/5 border-white/10 text-muted'
                }`}
                title={
                  isTrtDegraded
                    ? `TensorRT degraded to ${activeProvider.toUpperCase()}: ${trtFailureReason}`
                    : ''
                }
              >
                {isTrtDegraded ? '⚠️' : '⚡'} TensorRT {
                  isTrtActive
                    ? (p.trt_precision || 'mixed')
                    : isTrtDegraded
                    ? `(Inactive → ${activeProvider.toUpperCase()})`
                    : (p.trt_precision || 'mixed')
                }
              </span>
              <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-nano font-semibold border ${isCudaActive && !isTrtActive ? 'bg-cyan-500/15 border-cyan-500/30 text-cyan-300' : 'bg-white/5 border-white/10 text-muted'}`}>
                ⚡ CUDA Active
              </span>
              <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-nano font-semibold border ${p.perf_nvdec !== 'off' ? 'bg-cyan-500/15 border-cyan-500/30 text-cyan-300' : 'bg-white/5 border-white/10 text-muted'}`}>
                🎬 NVDEC GPU Decode
              </span>
              <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-nano font-semibold border ${(p.output_video_codec === 'hevc_nvenc' || p.output_video_codec === 'h264_nvenc') ? 'bg-purple-500/15 border-purple-500/30 text-purple-300' : 'bg-white/5 border-white/10 text-muted'}`}>
                🎥 NVENC GPU Encode
              </span>
              <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-nano font-semibold border ${p.perf_batch_swap !== 'off' ? 'bg-amber-500/15 border-amber-500/30 text-amber-300' : 'bg-white/5 border-white/10 text-muted'}`}>
                📦 Batched Swap (X-Frame)
              </span>
              <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-nano font-semibold border ${p.auto_thread_selection ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-300' : 'bg-white/5 border-white/10 text-muted'}`}>
                🌊 Dynamic Concurrency Scaling
              </span>
            </div>
          </div>

          <Select label="Provider" info="Inference sessions are built at startup — provider and precision changes take effect after restarting the app." {...bind('provider')} options={m.providers || []} />

          {/* Provider Capability & Admission Status */}
          <div className="flex flex-col gap-2 -mt-2 mb-1">
            <div className="flex flex-wrap items-center gap-2 text-xs text-white/70">
              <span className="font-medium text-white/50">Runtime status:</span>
              <span className={`px-2 py-0.5 rounded-md text-nano font-bold uppercase tracking-wider ${isTrtActive ? 'bg-emerald-500/20 text-emerald-300 border border-emerald-500/40' : isCudaActive ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40' : 'bg-white/10 text-white/80 border border-white/20'}`}>
                Active: {activeProvider}
              </span>
              <span className={`px-2 py-0.5 rounded-md text-nano font-bold uppercase tracking-wider ${isTrtAvailable ? 'bg-emerald-500/10 text-emerald-300/80 border border-emerald-500/20' : 'bg-white/5 text-muted border border-white/10'}`}>
                TRT Available: {isTrtAvailable ? 'Yes' : 'No'}
              </span>
              <span className={`px-2 py-0.5 rounded-md text-nano font-bold uppercase tracking-wider ${isTrtAllowed ? 'bg-emerald-500/10 text-emerald-300/80 border border-emerald-500/20' : 'bg-amber-500/10 text-amber-300/80 border border-amber-500/20'}`}>
                TRT Policy: Allowed on all RTX VRAM tiers
              </span>
              {requestedProvider !== activeProvider && (
                <span className="text-amber-300/80 text-nano">
                  • Configured: {requestedProvider.toUpperCase()} (Restart required to apply)
                </span>
              )}
              {admittedProvider !== requestedProvider && !isTrtDegraded && (
                <span className="text-rose-300/80 text-nano">
                  • Admitted: {admittedProvider.toUpperCase()}
                </span>
              )}
            </div>

            {isTrtDegraded && (
              <div className="p-3 rounded-xl bg-amber-500/10 border border-amber-500/30 text-xs text-amber-200/90 flex flex-col gap-1">
                <div className="flex items-center gap-1.5 font-bold text-amber-300">
                  <span>⚠️</span>
                  <span>TensorRT Unavailable (Active Session: {activeProvider.toUpperCase()})</span>
                </div>
                <p className="text-white/70">
                  {trtFailureReason || 'TensorRT runtime is unavailable or failed initialization on this session.'}
                </p>
                <p className="text-muted text-nano">
                  TensorRT controls remain configured below and will take effect when TensorRT runtime is active.
                </p>
              </div>
            )}
          </div>

          {showTrtSettings && (
            <div className="-mt-1 mb-1">
              <div className="text-xs font-medium text-white/50 mb-1">TensorRT engine cache</div>
              <TrtCachePanel notify={notify} />
            </div>
          )}

          <div className="mt-3 mb-2">
            <EnhancerSettings />
          </div>

          {showTrtSettings && (
            <Select
              label="Precision mode (TensorRT)"
              info={
                isTrtActive
                  ? "mixed = recommended (FP16 for speed, with GPEN 256, XSeg, the landmark models and other sensitive networks kept on FP32); fp32 = every model at FP32, slowest. Applies after app restart."
                  : `TensorRT is currently inactive (${trtFailureReason || activeProvider}). Configured precision is preserved and will take effect when TensorRT runtime is available.`
              }
              {...bind('trt_precision', 'mixed')}
              options={m.trt_precisions ?? ['mixed', 'fp32']}
              disabled={!isTrtActive}
            />
          )}
          {showTrtSettings && (
            <Select
              label="Swap model quantization (INT8/FP8)"
              info="Experimental. Runs the swap model on a native TensorRT engine calibrated on real face crops (tools/build_calibration_set.py). auto = FP8 on RTX 40-series, INT8 on RTX 30-series, FP16 on older cards. Measured on an RTX 4070: FP8 does not execute on TensorRT 10.9 (stays on ORT), and INT8 loses identity (-0.026). Keep off. Applies after app restart."
              {...bind('swap_quantization', 'off')}
              options={['off', 'auto', 'fp8', 'int8', 'fp16']}
              disabled={!isTrtActive}
            />
          )}
          <Toggle label="Force CPU for face analyser" {...bindToggle('force_cpu')} />
          </FilterSection>
          <FilterSection title="TensorRT build options (restart to apply)" icon={Icon.meter} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
          {showTrtSettings && <>
            {isTrtDegraded && (
              <div className="p-2.5 rounded-xl bg-amber-500/10 border border-amber-500/20 text-xs text-amber-200/90 -mt-1 mb-2">
                <span className="font-semibold text-amber-300">Note: </span>
                TensorRT builder optimization, auxiliary streams, and CUDA graph controls are configured for TensorRT, but active runtime is currently {activeProvider.toUpperCase()}.
              </div>
            )}
            <Select
              label="TensorRT builder optimization"
              info="Build-time tactic search level. 3 is the safe performance baseline documented by ONNX Runtime; changing it creates a separate engine cache namespace and rebuilds engines on the next restart."
              {...bind('trt_builder_optimization_level', 3)}
              options={['1', '2', '3', '4', '5']}
              disabled={!isTrtActive}
            />
            <Select
              label="TensorRT auxiliary streams"
              info="-1 lets TensorRT choose. 0 minimizes memory and is useful on the RTX 3060. Higher values may improve overlap but consume more VRAM; compare against a representative render before using them."
              {...bind('trt_auxiliary_streams', -1)}
              options={['-1', '0', '1', '2', '3', '4']}
              disabled={!isTrtActive}
            />
            <Toggle
              label="TensorRT CUDA graphs (experimental)"
              info="Opt-in only. Best for fixed-shape repeated inference; compare it against the current settings on a representative render before enabling. Requires an app restart."
              {...bindToggle('trt_cuda_graph')}
              disabled={!isTrtActive}
            />
          </>}
          </FilterSection>
            </div>
                <Section title="Auto-tune (provider, swap batch, NVENC)" icon={Icon.meter} className="mb-4">
                  <AutoTunePanel
                    notify={notify}
                    onSettingsApplied={async () => {
                      try {
                        const fresh = await getJSON('/api/settings');
                        if (fresh && typeof fresh === 'object') setSettings((s) => ({ ...s, ...fresh }));
                      } catch (err) {
                        reportFailure('Reloading settings', err);
                        // ignore
                      }
                    }}
                  />
                </Section>
          </>
        )}

        {show('cpu') && (
          <div className="columns-1 md:columns-2 xl:columns-3 4xl:columns-4 gap-4 [column-fill:_balance]">
          <FilterSection title="CPU threads & memory" icon={Icon.cpu} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
          <Toggle
            label="Auto thread selection"
            info="Automatically scale thread execution dynamically for the selected hardware tier and workload mode (Standard, Enhanced, Heavy)."
            {...bindToggle('auto_thread_selection')}
          />

          {!(p.auto_thread_selection ?? true) && (
            <Slider label="Max threads" info="default 3 (Manual mode)" min={1} max={32} step={1} {...bind('max_threads', 3)} />
          )}
          <Slider label="Max memory (GB)" info="0 = no limit" min={0} max={128} step={1} {...bind('memory_limit', 0)} />

          </FilterSection>
            <Section title="P/E-core placement" icon={Icon.cpu} className="break-inside-avoid mb-4">
              <p className="text-mini leading-relaxed text-muted">
                By default the operating system's scheduler places the worker threads on P and E cores itself, and that is what
                the measured defaults assume. An explicit policy exists for controlled A/B runs: set
                {' '}<code className="font-mono text-white/70">ROOP_CPU_DISTRIBUTION</code> in the launcher environment
                to <code className="font-mono text-white/70">p_only</code> or <code className="font-mono text-white/70">p_plus_e</code> and
                restart. It is deliberately not a setting here, because affinity is never inferred and a wrong choice costs speed.
              </p>
            </Section>
        <FilterSection title="Thread pools & advanced performance (restart to apply)" icon={Icon.meter} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
          <p className="text-xs text-muted -mt-2">These override the launcher env and the VRAM auto-tuner. Leave on "auto" unless you know what you're tuning. Changes take effect after restarting the app.</p>

          <Select label="Swapper TRT pool" info="ROOP_TRT_POOL — TensorRT contexts for the SWAPPER only; it does not affect face detection. 'auto' selects by VRAM: <7GB = 0 (single context, TensorRT remains enabled), 7-11.5GB = 2, 11.5-15.5GB = 2, 15.5GB+ = 4. Lower this first if you need to free VRAM for another pool. 0 on a small card is deliberate and costs little: the pooled config needs 4100MB against 2346MB, which a 6GB card cannot pay beside the desktop, and since the GPU lock was split per stage the unpooled path measures 20.84 fps against the pooled 22.22. TAKES EFFECT ON RESTART: pool sizes are baked into the TensorRT contexts when the models load, so changing this writes the setting but the current backend keeps running the old value — restart the app to apply it. Diagnostics shows what is actually running." {...bind('perf_trt_pool', 'auto')} options={m.pool_sizes || ['auto', '1', '2', '3', '4', '5', '6', '7', '8']} />
          <Select label="Detect/Mask pool" info="ROOP_DETMASK_POOL — TensorRT contexts for face detection and masking, and the width of 'Analyzing faces'. LOWERING it slows that stage close to proportionally. DO NOT just raise it to match Max threads. Each instance carries its own model set plus a copy of the detector (retinaface_r50 is ~104MB), and on a 12GB card 8 does not fit alongside the swapper pool: measured, it ran out of VRAM and thrashed from 11.8 fps down to 0.5 and still falling, at 95% VRAM. The auto tier (12GB = 2) is chosen to leave that headroom. TAKES EFFECT ON RESTART: pool sizes are baked into the TensorRT contexts when the models load, so changing this writes the setting but the current backend keeps running the old value — restart the app to apply it. Diagnostics shows what is actually running. If you raise it, go one step at a time and watch VRAM — 5 or 6 may fit, 8 does not. Raising it only helps when the stage is DETECTION-bound. Check STAGE TIMING (ROOP_PROFILE=1): if track_decode per frame exceeds track_detect divided by this pool size, the stage is waiting on the video decoder instead and more instances buy nothing but VRAM." {...bind('perf_detmask_pool', 'auto')} options={m.pool_sizes || ['auto', '1', '2', '3', '4', '5', '6', '7', '8']} />
          <Select label="Detector pool" info="ROOP_DETECTOR_POOL — Independent instances of the standalone DETECTOR, as distinct from the detect/mask pool above. The hybrid engines (retinaface, yoloface, yunet) bring their own detector and only borrow buffalo_l's aux models, so widening the detect/mask pool alone parallelises recognition and landmarks while the detector itself stays single-file. 'auto' follows the detect/mask pool. The two do not necessarily want the same width: on an RTX 4070 the benchmark measured the detector still scaling at 4 instances while recognition plateaued at 2. Turn this DOWN before the detect/mask pool when VRAM is tight — retinaface_r50 is ~104MB per instance (yoloface_8n ~9MB, yunet ~350KB, so those are nearly free). TAKES EFFECT ON RESTART: pool sizes are baked into the TensorRT contexts when the models load, so changing this writes the setting but the current backend keeps running the old value — restart the app to apply it. Diagnostics shows what is actually running." {...bind('perf_detector_pool', 'auto')} options={m.pool_sizes || ['auto', '1', '2', '3', '4', '5', '6', '7', '8']} />
          <Select label="Expression pool" info="ROOP_EXPR_POOL — TensorRT contexts for the LivePortrait expression restorer, the most expensive per-face stage there is (a full re-render: 5 models, one of them a 421MB generator). Only allocated when expression restore is actually on. 'auto' is VRAM-tiered: below 11.5GB = 0 (single context), above = 2, which was measured +28% on the stage. Raise to 3 only if STAGE TIMING shows 'expression' total/wall-clock exceeding the slot count — i.e. threads queueing for a slot. Each slot is ~537MB of weights, the largest of any pool here. TAKES EFFECT ON RESTART: pool sizes are baked into the TensorRT contexts when the models load, so changing this writes the setting but the current backend keeps running the old value — restart the app to apply it. Diagnostics shows what is actually running." {...bind('perf_expr_pool', 'auto')} options={m.pool_sizes || ['auto', '1', '2', '3', '4', '5', '6', '7', '8']} />
          <Select label="Encoder preset" info="ROOP_ENCODER_PRESET — Encoding speed preset. 'auto' selects: 'faster' for CPU encoders (libx264/libx265), and 'p5' (VBR HQ) for NVENC GPU encoders." {...bind('perf_encoder_preset', 'auto')} options={m.encoder_presets || ['auto', 'faster', 'fast', 'medium']} />
          <Select label="CPU OpenCV kernel threads" info="Controls resize/warp kernels inside each frame worker. Auto uses up to 2 on a large desktop such as the 4070, and 1 on the 3060 tier to avoid oversubscription. Validate with a representative render." {...bind('cpu_opencv_threads', 'auto')} options={['auto', '1', '2', '3', '4']} />
          <Select label="ONNX intra-op threads" info="ROOP_ORT_INTRA_THREADS — Threads ONNX Runtime uses for the math INSIDE a single operator. This multiplies against the frame-worker count rather than adding to it: 10 workers at 4 intra-op threads is 40 threads competing for the same cores, which is why the ceiling is 4. 'auto' lets the app choose per hardware tier. Matters most on a CPU-only machine, where it is the main lever there is." {...bind('cpu_ort_intra_threads', 'auto')} options={['auto', '1', '2', '3', '4']} />
          <Select label="ONNX inter-op threads" info="ROOP_ORT_INTER_THREADS — Threads ONNX Runtime uses to run INDEPENDENT nodes of a graph in parallel. Capped at 2: this pipeline already runs many sessions concurrently, so a wide per-session pool oversubscribes rather than helping. 'auto' lets the app choose." {...bind('cpu_ort_inter_threads', 'auto')} options={['auto', '1', '2']} />
          <Select label="FFmpeg encoder threads" info="ROOP_FFMPEG_THREADS — Threads handed to the software video encoder. Keeps the encoder's CPU pool separate from the frame workers so it cannot multiply the Python/ORT/OpenCV budget. Irrelevant when encoding on NVENC, which does the work on the GPU's dedicated engine. 'auto' lets the app choose." {...bind('cpu_ffmpeg_threads', 'auto')} options={['auto', '1', '2', '4', '8']} />
          <Select label="GPU video decode (NVDEC)" info="ROOP_NVDEC — Decode the source video on the GPU's dedicated NVDEC engine (ffmpeg -hwaccel cuda) instead of CPU cv2, speeding up the analysis pre-pass and the swap pass decode. 'auto'/'on' = enabled behind a per-file probe with automatic CPU fallback; 'off' = always CPU." {...bind('perf_nvdec', 'auto')} options={m.tristate || ['auto', 'on', 'off']} />
          <Select label="Batched swap" info="ROOP_BATCH_SWAP — Groups face tiles to process them in a single batched GPU pass. 'auto' defaults to 'on'." {...bind('perf_batch_swap', 'auto')} options={m.tristate || ['auto', 'on', 'off']} />
          <Select label="Stage profiling (terminal)" info="ROOP_PROFILE — Prints a detailed performance execution breakdown in the terminal window. 'auto' defaults to 'on'." {...bind('perf_profile', 'auto')} options={m.tristate || ['auto', 'on', 'off']} />
          <Select label="ONNX memory arena" info="ROOP_CUDA_ARENA_STRATEGY — How the CUDA allocator grows its arena. 'kSameAsRequested' allocates exactly what each request needs, which keeps the footprint tight when several pooled contexts each hold their own arena; 'kNextPowerOfTwo' rounds up, trading memory for fewer allocations and less fragmentation over a long render. 'auto' leaves core.py's own default (kSameAsRequested) alone. TAKES EFFECT ON RESTART: the value is read once when the CUDA provider is built." {...bind('perf_ort_arena_strategy', 'auto')} options={['auto', 'kSameAsRequested', 'kNextPowerOfTwo']} />
          <Select label="cuDNN conv algorithm search" info="ROOP_CUDNN_CONV_ALGO — How ONNX Runtime plans convolutions. HEURISTIC is the default and is 55-241% faster than DEFAULT across this app's models. It is NOT safe everywhere: on some devices the CodeFormer family (Codeformer, Codeformer fp16, UltraMax, Restoreformer++) fails every convolution under HEURISTIC and the pipeline silently writes the ORIGINAL frame while the swap audit still reports 100% success. The per-device probe already lowers just the affected models, so leave this on 'auto' unless you are deliberately testing — a global override here does not bypass that probe, but it does change every other model. TAKES EFFECT ON RESTART." {...bind('perf_cudnn_conv_algo', 'auto')} options={['auto', 'DEFAULT', 'HEURISTIC', 'EXHAUSTIVE']} />
          <TextInput label="Provider memory limit (MiB)" info="ROOP_CUDA_MEM_LIMIT — A ceiling on how much VRAM the CUDA provider's allocator may take, in MiB. 'auto' means no limit, which is the default and is usually right: the limit does not make models smaller, it makes an over-large pool fail sooner and louder instead of paging. Useful when sharing the GPU with another application. TAKES EFFECT ON RESTART." {...bind('perf_gpu_mem_limit', 'auto')} placeholder="auto" />
          <Slider label="VRAM safety margin (GB)" info="Free VRAM the governor keeps in reserve when it plans a render. It estimates the job (models x contexts x swap batch, NVDEC surfaces at the video's resolution), learns the real peak after each render, and when the job would eat into this margin lowers the cross-frame swap batch first, then the number of TensorRT contexts. The look never changes: GPEN keeps the size you chose, and the terminal says when memory is short. It never refuses a render. Takes effect on the next render." min={0.5} max={4} step={0.25} {...bind('vram_safety_margin_gb', 1.5)} />
          <Select label="Cross-frame swap batch" info="ROOP_BATCH_SWAP_MAX -- how many face crops the batcher coalesces into one swap inference. 'auto' keeps the tiered default (up to the worker count on 12GB+, 4 below); 1 turns cross-frame batching off. The VRAM governor can lower it per render. Takes effect on the next render." {...bind('perf_batch_max', 'auto')} options={['auto', '1', '2', '4', '8']} />
          <Select label="NVENC preset" info="ROOP_NVENC_PRESET -- p1 fastest ... p7 slowest/best compression at the same quality (-cq). The encoder runs alongside the render, so a preset that already keeps up buys no wall clock; auto-tune picks the best one that encodes at 2x your render rate. 'auto' = p5. Only used with h264_nvenc / hevc_nvenc. Takes effect on the next render." {...bind('perf_nvenc_preset', 'auto')} options={['auto', 'p1', 'p2', 'p3', 'p4', 'p5', 'p6', 'p7']} />
          <Select label="CUDA affine warp" info="ROOP_GPU_AFFINE -- warp the swapper's secondary crop on the GPU (bicubic) instead of OpenCV (Lanczos). 'auto' = on, as shipped. 'off' is for an exact-pixel comparison against OpenCV. Takes effect on the next render." {...bind('perf_gpu_affine', 'auto')} options={m.tristate || ['auto', 'on', 'off']} />
          <Select label="Pinned host buffers (zero-copy)" info="ROOP_PINNED_BUFFERS -- page-locked host memory for decoded frames and crops, so GPU uploads skip a staging copy. 'auto' = on whenever CUDA is present. 'off' falls back to ordinary memory (useful if the system is short of RAM). Takes effect on the next render." {...bind('perf_pinned_buffers', 'auto')} options={m.tristate || ['auto', 'on', 'off']} />
          <Slider label="Skip restorer below face size (px)" info={`ROOP_ENHANCE_MIN_FACE_PX -- do not run the face restorer on faces whose shorter detected-box side is under this many pixels in the frame; the swapped crop is pasted as-is. A 512px restoration of a 70px face is detail the paste throws away, and the restorer is the one stage that costs its network's full GPU time. 0 = off (default) because this changes how small faces look; 96 is a sensible start. A face has to grow 15% past the limit before it is restored again, so one at the edge does not flicker. The terminal prints how many faces were skipped. Takes effect on the next render.${Number(p.enhance_min_face_px ?? 0) > 0 ? ' CURRENTLY ON.' : ''}`} min={0} max={256} step={8} {...bind('enhance_min_face_px', 0)} />
          <Slider label="Face tracking interval (frames)" info={`ROOP_TEMPORAL_STEP -- detect faces every Nth frame in the tracking pre-pass and INTERPOLATE the ones between. Leave it at 1: at 2, landmark error on turned heads measured 6x worse (13.9% of eye distance at p95), and interpolated faces skip the identity checks. Raise it only for static, near-frontal footage.${Number(p.temporal_step ?? 1) > 1 ? ' CURRENTLY ABOVE 1.' : ''}`} min={1} max={10} step={1} {...bind('temporal_step', 1)} />
        </FilterSection>
          <FilterSection title="Distributed render" icon={Icon.meter} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
            <Slider label="Overlap per chunk (frames)" info="Extra context on each side of a distributed render chunk. Only the chunk's own frames are written." min={30} max={120} step={1} {...bind('distributed_halo_frames', 30)} />
          </FilterSection>
          </div>
        )}

        {show('paths') && (
          <>
            <div className="columns-1 md:columns-2 xl:columns-3 4xl:columns-4 gap-4 [column-fill:_balance]">
            <FilterSection title="Server" icon={Icon.settings} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
              <Toggle label="Public server (share)" {...bindToggle('server_share')} />
              <Toggle label="Clear output folder before each run" {...bindToggle('clear_output')} />
              <TextInput label="Server name" info="blank = local" {...bind('server_name', '')} placeholder="127.0.0.1" />
              <TextInput label="Server port" info="0 = default" type="number" {...bind('server_port', 0)} />
              <TextInput label="Filename output template" info="{file} {time} {date} {i} {timestamp}" {...bind('output_template', '')} placeholder="{file}_{timestamp}" />
              <TextInput label="Faceset library folder" info="Where saved facesets live. Blank = app/facesets. Point at a cloud folder (OneDrive/Dropbox/Google Drive) to sync facesets across devices." {...bind('faceset_library_path', '')} placeholder="e.g. C:\Users\you\OneDrive\roop-facesets" />
            </FilterSection>
            <FilterSection title="Output" icon={Icon.outputs} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
              <Select label="Image format" {...bind('output_image_format')} options={m.image_formats || ['jpg', 'png']} />
              <Select label="Video format" {...bind('output_video_format')} options={m.video_formats || ['mp4', 'mkv', 'webm']} />
              <Select label="Video codec" {...bind('output_video_codec')} options={m.video_codecs || ['libx264', 'libx265']} />
              {(() => {
                // NVENC codecs use -cq (a different scale than libx264/265 -crf); the
                // same number produces a much bigger, near-lossless file on GPU encoders.
                // Make the label/help reflect which rate control is actually in effect.
                const codec = p.output_video_codec || '';
                const isNvenc = /_nvenc$/.test(codec);
                // Encoder-accepted range: x264/x265 and NVENC -cq stop at 51, the
                // VP9/AV1 family at 63. The slider used to go to 100; past the limit
                // libx265 (the default) and both NVENC encoders fail the render
                // outright, while libx264 quietly clamps. Measured, not assumed.
                const qMax = /libvpx|vp9|aom|av1/i.test(codec) ? 63 : 51;
                const qLabel = isNvenc ? 'Video quality (cq)' : 'Video quality (crf)';
                const qInfo = isNvenc
                  ? `NVENC uses -cq, not CRF: LOWER = bigger/near-lossless (14 is huge). Try ~23 for a normal-size file. Max ${qMax}.`
                  : `default 14 (libx264/265 CRF: lower = bigger). Try ~23 for a normal-size file. Max ${qMax}.`;
                return (
                  <Slider label={qLabel} info={qInfo} min={0} max={qMax} step={1} {...bind('video_quality', 14)} value={Math.min(p.video_quality ?? 14, qMax)} />
                );
              })()}
              <Select label="HDR / high-bit-depth colour path" info="ROOP_HDR — auto: a PQ/HLG source, or any source deeper than 8 bits, is decoded at full depth, shown to the models through an ACEScg to Rec.709 view, and written back at 10 bit in the SOURCE's own curve, primaries and tags. Only the pixels the swap changed are re-encoded; every other pixel keeps its original code value. off: the legacy 8-bit path. on: also for 8-bit sources." {...bind('hdr_pipeline', 'auto')} options={['auto', 'on', 'off']} />
              <Select label="Source transfer curve (HDR)" info="ROOP_HDR_TRANSFER — auto reads the stream tag (PQ, HLG, BT.709). S-Log3 and Canon Log have no tag of their own (cameras write bt709 or nothing), so choose them here for Log footage." {...bind('hdr_source_transfer', 'auto')} options={['auto', 'pq', 'hlg', 'bt709', 'slog3', 'clog', 'clog2', 'clog3']} />
              <Select label="Source colour primaries (HDR)" info="ROOP_HDR_PRIMARIES — auto reads the stream tag; a Log curve over a bt709/missing tag assumes its camera gamut (S-Gamut3.Cine for S-Log3, Cinema Gamut for Canon Log)." {...bind('hdr_source_primaries', 'auto')} options={['auto', 'bt709', 'bt2020', 'p3d65', 'dcip3', 'sgamut3', 'sgamut3cine', 'cinemagamut']} />
              <Select label="HDR output codec" info="ROOP_HDR_CODEC — auto keeps your video codec when it can carry 10 bit (hevc_nvenc, av1_nvenc, libx265) and otherwise picks HEVC (h264_nvenc has no 10-bit profile). NVENC output is p010le with PQ/HLG/BT.2020 tags; only libx265 also carries HDR10 mastering-display / MaxCLL SEI." {...bind('hdr_output_codec', 'auto')} options={['auto', 'hevc_nvenc', 'av1_nvenc', 'libx265']} />
              <Toggle label="Use OS temp folder" {...bindToggle('use_os_temp_folder')} />
              <Toggle label="Show video in browser (re-encodes)" {...bindToggle('output_show_video')} />
              <Toggle label="Label output as synthetic media (metadata tag)" info="Writes a comment + synthetic_media=true tag into MP4/MKV/WebM, PNG and JPEG output. Pixels are untouched. A label, not a signature: a re-encode can strip it." {...bindToggle('synthetic_label')} />
              <Toggle label="Visible watermark on output" info="Stamps the text below on every output frame (bottom-right). Alters pixels; off by default." {...bindToggle('synthetic_watermark')} />
              <TextInput label="Watermark text" {...bind('synthetic_watermark_text', 'AI face swap')} placeholder="AI face swap" />
              <Toggle label="Cryptographic provenance signer (offline)" info="Embeds offline HMAC-SHA256 structured manifest with hardware receipt hash and synthetic media disclosure into MP4/MOV atoms and PNG/WebP chunks (100% offline)." {...bindToggle('enable_provenance_signer')} />
              <Toggle label="Imperceptible DCT frequency watermark" info="Embeds imperceptible 2D DCT luminance watermark (PSNR > 42 dB) carrying cryptographic tamper-evident payload." {...bindToggle('embed_provenance_watermark')} />
              <TextInput label="Provenance synthetic media disclosure text" info="Disclosure text stored inside signed provenance manifest metadata." {...bind('provenance_disclosure', 'Synthetic Media Generated by Roop Ultimate (100% Offline Local Engine)')} />
            </FilterSection>
            </div>
                <StorageManager notify={notify} />
          </>
        )}

        {show('diagnostics') && (
          <>
            <RuntimeSections runtime={progress?.runtime} />
                {/* Hardware Benchmark & Optimization Suite */}
                <BenchmarkPanel
                  notify={notify}
                  onSettingsApplied={async () => {
                    try {
                      const fresh = await getJSON('/api/settings');
                      if (fresh && typeof fresh === 'object') {
                        setSettings((s) => ({ ...s, ...fresh }));
                      }
                    } catch (err) {
                      reportFailure('Reloading settings', err);
                      // ignore
                    }
                  }}
                />
                {/* Standing environment evidence and the update compatibility verdict.
                    Both were previously unreachable while idle: the runtime report only
                    rendered inside the Processing tab, and the updater's classification
                    only existed once you had already run the updater. */}
                <EnvironmentHealth notify={notify} meta={meta} />
          </>
        )}

        {show('general') && (
          <div className="columns-1 md:columns-2 xl:columns-3 4xl:columns-4 gap-4 [column-fill:_balance]">
            {/* "Theme" belongs in the title: the search matches on a child's label
                or info, and this section's children are a bare heading and the
                gallery — neither carries one, so under the old title searching for
                the most obvious word for this control hid it. */}
            <FilterSection title="Appearance & Theme" icon={Icon.theme} query={query}>
              {/* Light/dark pairing. With this on, `selected_theme` is ignored and
                  the OS decides which half of the pair is live — so the gallery
                  below switches to picking that half rather than the theme. */}
              <div className="rounded-xl bg-white/[0.03] border border-white/10 p-3 space-y-3">
                <Toggle
                  label="Follow system light / dark"
                  info="Use the operating system's appearance setting to pick between a dark and a light theme automatically, instead of one fixed theme."
                  checked={!!p.theme_follow_system}
                  onChange={(v) => setMany({ theme_follow_system: v })}
                />
                {p.theme_follow_system && (
                  <div className="grid grid-cols-2 gap-2">
                    <Select
                      label="When dark"
                      value={p.theme_dark || 'Default'}
                      onChange={(v) => setMany({ theme_dark: v })}
                      options={darkNames}
                    />
                    <Select
                      label="When light"
                      value={p.theme_light || 'Glass Light'}
                      onChange={(v) => setMany({ theme_light: v })}
                      options={lightNames}
                    />
                  </div>
                )}
              </div>

              <div className="flex items-center justify-between mb-1">
                <span className="text-xs font-medium text-white/70">Interface Theme</span>
                <span className="text-micro text-accent font-bold">
                  {p.theme_follow_system ? 'Following system' : (p.selected_theme || 'Default')}
                </span>
              </div>
              <ThemeGallery
                value={p.theme_follow_system ? null : p.selected_theme}
                customThemes={p.custom_themes}
                onChange={(v) => setMany({ selected_theme: v, theme_follow_system: false })}
                onCreate={() => setStudio({ open: true, initial: null })}
                onEdit={(t) => setStudio({ open: true, initial: t })}
              />
            </FilterSection>
            <FilterSection title="3-stage pipeline" icon={Icon.meter} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
              <PipelineControls
                label="Swapper model Restorer mode Auto-Bypass Restorer on >=256px Native Swap Pre-pass optical-flow stride Temporal Smart-Skip"
                modified={pipelineModified.length > 0}
                modifiedKeys={pipelineModified}
                values={p}
                models={m.swap_models}
                onChange={set}
                onChangeMany={setMany}
                bind={pipelineBind}
              />
              <p className="text-note text-muted">The same four controls sit on the Face Swap tab. Stride, Smart-Skip and the restorer bypass take effect on the next render; they are re-exported when the setting is saved.</p>
            </FilterSection>
          <FilterSection title="Detection defaults" icon={Icon.faces} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
          <Slider
            label="Face detection threshold"
            min={0.10}
            max={0.90}
            step={0.05}
            {...bind('face_detector_threshold', 0.60)}
          />
          <Slider
            label="Overlap NMS threshold"
            min={0.10}
            max={0.90}
            step={0.05}
            {...bind('face_detector_nms', 0.40)}
          />
          <Select
            label="Detector scale pyramid"
            info="Multi-scale dynamic pyramid levels for close-up faces (> 75% height or border-cut). 'auto' triggers pyramid dynamically when close-ups are encountered."
            {...bind('detector_scale_pyramid', 'auto')}
            options={['auto', '0.5,0.75,1.0', '0.5,1.0', '0.75,1.0', 'none']}
          />
          </FilterSection>
            <FilterSection title="Identity &amp; tracking" icon={Icon.users ?? Icon.meter} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
              <p className="text-xs text-muted -mt-2">Who the pipeline thinks each face is, and how it follows them between frames. Every one of these ships ON and "auto" keeps it that way — turn one off only to see what it was doing. The tracking settings apply to the next render; recognition model, demarcation, stitching, outcome guard, upright re-measure and process priority need a restart.</p>
              <Select label="Recognition model" info="ROOP_ADAFACE — Which model decides whether two faces are the same person. 'default' is buffalo_l's w600k; 'adaface' is a second model with its own distance scale, and every identity constant in the pipeline is rescaled to match it rather than reused blindly, so the gates keep their intended relationship to the match threshold. Worth trying when people who look alike keep getting confused." {...bind('recognizer', 'default')} options={m.recognizers || ['default', 'adaface']} />
              <Slider label="Identity confidence threshold" info="ROOP_IDENTITY_CONFIDENCE_THRESHOLD — Minimum cosine similarity (0.0 to 1.0) required to swap a face. A face on a tracked person also passes when its track's identity clears the bar, so a blurred or hand-covered frame of that person stays swapped instead of flickering off; an untracked face below it is skipped rather than mapped onto an incorrect person. 0.0 disables." min={0.0} max={1.0} step={0.01} {...bind('identity_confidence_threshold', 0.0)} />
              <Select label="Interacting-face demarcation" info="ROOP_FACE_DEMARCATE — When two swapped faces touch, decides which pixels belong to whom along the contact boundary instead of letting the two swaps bleed into each other. Off = the older behaviour, where a face near the join could take on its neighbour's swap." {...bind('face_demarcate', 'auto')} options={m.tristate || ['auto', 'on', 'off']} />
              <Select label="Track stitching" info="ROOP_TRACK_STITCH — Chains fragments of one person's track back together after a cut or a brief occlusion. Without it a broken track loses its source assignment and the swap switches off for whole stretches — that symptom is usually a broken track, not a failed match." {...bind('track_stitch', 'auto')} options={m.tristate || ['auto', 'on', 'off']} />
              <Select label="Swap outcome guard" info="ROOP_VERIFY_SWAP — Re-detects the swapped result and undoes the swap when the face is no longer where the original was. It exists for one specific failure: past roughly 90 degrees of yaw a head shows cheek and ear and no face, the detector still reports one confidently, and a whole frontal face gets painted onto the side of a head pointing away. Costs one extra detection per swapped face, and only on faces that are rolled or well off-axis." {...bind('verify_swap', 'auto')} options={m.tristate || ['auto', 'on', 'off']} />
              <Select label="Upright re-measure (rolled faces)" info="ROOP_UPRIGHT_REMEASURE — Re-reads a heavily rolled or upside-down face on an uprighted frame before anything uses its keypoints or embedding. On an inverted face the detector does not fail, it succeeds badly: it returns confident keypoints for an upright face that is not there, which alone makes the same person score as a stranger and stops the swap entirely." {...bind('upright_remeasure', 'auto')} options={m.tristate || ['auto', 'on', 'off']} />
              <Select label="Pre-pass landmark filter" info="ROOP_PREPASS_FILTER -- the filter the tracking pre-pass runs over each face's keypoints and landmarks before the swap aligns to them. 'adaptive' (default): the causal velocity-ramped smoother; measured on three real clips it runs 1-5% of the eye distance behind a fast-moving head. 'zero_phase': the same smoother run forward and backward - the calmest on a still face, but it still smears fast turns (up to 8% of the eye distance off the raw track on the fastest clip). 'one_euro': an adaptive-cutoff 1-euro filter run forward and backward over the whole track at once (on the GPU for very long tracks) - no lag, still-frame jitter at or below 'adaptive', and fast motion held within 1-3% of the eye distance of the raw track. Takes effect on the next render." {...bind('prepass_landmark_filter', 'adaptive')} options={['adaptive', 'zero_phase', 'one_euro']} />
              <Select label="Tracking engine" info="ROOP_TRACKING_ENGINE -- samurai_sentry_tapnext: people are followed through covers, blur and hugs, and every swapped face is placed from the frames before and after it. classic: the older frame-by-frame tracking; most settings below then do nothing (the motion model for lost faces still works). Takes effect on the next render." {...bind('tracking_engine', 'samurai_sentry_tapnext')} options={['samurai_sentry_tapnext', 'classic']} />
              <Select label="Where faces are followed closely" info="ROOP_TRACKING_SPEED_MODE -- adaptive_fast: 24 face points on covered or lost faces (not turns, jumps, or blur alone), and SAM 2 where someone comes near a swapped face or the finder lost it. full_shot: every frame, much slower. ultra: all signs (including turns, jumps, and blur) with a wider view around the face, slower there, needs about 3.1 GB of free video memory. off: neither." {...bind('tracking_speed_mode', 'adaptive_fast')} options={['off', 'adaptive_fast', 'full_shot', 'ultra']} />
              <Select label="Face position smoothing" info="ROOP_TEMPORAL_SMOOTHER -- bidirectional_rts: each shot is smoothed forward and backward at once, so the swap does not trail behind a fast head. causal: only changes the filter of the first scan; the final placement is still smoothed both ways." {...bind('temporal_smoother_mode', 'bidirectional_rts')} options={['bidirectional_rts', 'causal']} />
              <Toggle label="No likeness check on covered faces" info="ROOP_OCCLUSION_GATED_IDENTITY -- A covered, blurred or turned-away face stays swapped while it stays on the track it was followed on, although it does not look like itself on that frame." {...bindToggle('occlusion_gated_identity')} />
              <Toggle label="Keep people in front of a swapped face" info="ROOP_BYSTANDER_CUTOUT -- When someone who is not swapped covers part of a swapped face, for example in a hug or a kiss, their face is cut out of the swap." {...bindToggle('bystander_foreground_cutout')} />
              <Select label="Model that follows people (SAM 2)" info="ROOP_SAM2_TRACKER_MODEL -- off: people are not followed, so nobody found that way is cut out of a swap. small needs weights that do not ship; without them tiny is used and the log says so." {...bind('sam2_tracker_model', 'sam2.1_hiera_tiny')} options={['sam2.1_hiera_tiny', 'sam2.1_hiera_small', 'off']} />
              <Select label="Motion model for lost faces" info="ROOP_FLOW_BACKEND -- What carries a face the finder lost. neuflow_v2 follows fast motion on the GPU; if it cannot run, the CPU method cv does it and the log says so." {...bind('flow_backend', 'neuflow_v2')} options={['neuflow_v2', 'cv', 'torch', 'auto']} />
              <Toggle label="Solve who is in front" info="ROOP_CONTACT_ZORDER: Works out over the whole shot which of two touching people is nearer, so the front person stays in front in a hug or a kiss. Also between two swapped faces." {...bindToggle('contact_zorder_solver')} />
              <Toggle label="Keep skin colour when covered" info="ROOP_OCCLUSION_COLOR_LOCK: When a hand, food or another person covers part of the face, the swap keeps the skin colour from when the face was last clear." {...bindToggle('occlusion_safe_color_lock')} />
              <Toggle label="Match motion blur" info="ROOP_VELOCITY_MOTION_BLUR: Blurs the swapped face along the way the head moves when the video itself is blurred there." {...bindToggle('velocity_matched_motion_blur')} />
              <Toggle label="Fade the enhancer smoothly" info="ROOP_ENHANCER_ATTENUATION: Fades the face enhancer in and out instead of switching it on or off, on fast motion and at its size limits." {...bindToggle('continuous_enhancer_attenuation')} />
              <Slider label="Source angle steadiness (degrees)" info="ROOP_SOURCE_ANGLE_HYSTERESIS: How far the head must turn before another source photo is used. Held while the face is covered or blurred. 0 turns it off." min={0} max={20} step={0.5} {...bind('source_angle_hysteresis_deg', 6.0)} />
              <Select label="Process priority" info="ROOP_PRIORITY — Windows scheduling priority class while rendering. 'high' is the default and finishes soonest; drop to 'normal' to keep the rest of the machine more responsive. EcoQoS power throttling is always opted out of regardless of this — being backgrounded by Windows used to cost real throughput, and that is not a setting." {...bind('process_priority', 'auto')} options={m.priorities || ['auto', 'high', 'above_normal', 'normal']} />
            </FilterSection>
            <FilterSection title="Surgical mouth &amp; occlusion (Stage 7)" icon={Icon.faces ?? Icon.meter} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
              <Toggle label="Restore dynamic original mouth" info="When speech or mouth opening (MAR) is detected, composite the original target mouth aperture with adaptive dental and tongue isolation." {...bindToggle('restore_original_mouth')} />
              <Slider label="Mouth open MAR threshold" info="Mouth Aspect Ratio (MAR) threshold (default 0.18) calculated from inner lip landmarks. When exceeded, activates mouth restoration sub-pass." min={0.05} max={0.5} step={0.01} {...bind('mouth_open_threshold', 0.18)} />
              <Toggle label="DFL XSeg occlusion governance" info="Run GPU XSeg occlusion inference to detect foreign objects (hands, microphones, glassware) and composite them cleanly in foreground." {...bindToggle('enable_xseg_occlusion')} />
              <Slider label="Occlusion erosion kernel size" info="Morphological erosion kernel size (1 - 5) for clean occlusion boundary trimming without border bleeding." min={1} max={5} step={1} {...bind('occlusion_erosion', 3)} />
              <Toggle label="Keep overlapping faces" info="Lower the score of an overlapping face detection instead of dropping it, so two touching faces are both kept." {...bindToggle('occlusion_soft_nms')} />
              <Slider label="Bridge hidden faces (frames)" info="The longest stretch a fully hidden face keeps its track and source." min={0} max={120} step={1} {...bind('occlusion_gap_bridge_max', 45)} />
              <Toggle label="Align covered faces by visible points" info="When part of a face is hidden, place the swap from the points that can still be seen." {...bindToggle('occlusion_weighted_alignment')} />
              <Toggle label="Fill covered crop before swap" info="Paint over a hand or another person inside the swap model's input, so it sees a whole face. The covering object is kept in the output." {...bindToggle('occlusion_crop_fill')} />
              <Toggle label="Layered compositing of touching faces" info="When faces touch or something is in front, swap each face from the untouched frame and combine the layers back to front." {...bindToggle('occlusion_rgba_layers')} />
              <Select label="Who-is-in-front estimator" info="How the paint order of touching faces is judged. off: by size on screen. depth_anything_v2 needs weights that do not ship." {...bind('occlusion_depth_backend', 'auto')} options={['auto', 'geometry', 'off', 'depth_anything_v2']} />
              <Toggle label="Pose-aware identity across cover" info="Keep matching a face that turns while hidden by blending its identity across the gap." {...bindToggle('occlusion_pose_emb_interp')} />
              <Toggle label="Soften enhancer on covered / turned faces" info="Fade the face enhancer on heavily covered or steeply turned faces, so it does not invent features along the cover." {...bindToggle('occlusion_damped_enhance')} />
              <Slider label="Layer seam smoothing" info="Weight of the current frame at a layer edge. Lower is smoother; 0 turns it off." min={0} max={1} step={0.05} {...bind('occlusion_seam_ema_alpha', 0.35)} />
            </FilterSection>
            <Section title="Identity API: embedding backend" icon={Icon.faces} className="break-inside-avoid mb-4">
              <RecognitionPanel notify={notify} onApplied={(sel) => setSettings((s) => mergeSelection(s, sel))} />
            </Section>
            <FilterSection title="Lighting &amp; Harmonization" icon={Icon.theme} query={query} onlyModified={onlyModified} onResetKeys={resetKeys}>
              <Toggle label="Light Harmonizer" info="Neural environment re-lighting and normal harmonization: decomposes 3D surface normals, diffuse albedo, and specular environment maps from the scene to re-shade the swapped face, restore corneal catchlights, and cast dynamic shadows." {...bindToggle('light_harmonizer')} />
              <Slider label="Key light intensity" min={0} max={2} step={0.05} {...bind('light_harmonizer_key_intensity', 1.0)} />
              <Slider label="Ambient light bias" min={-0.5} max={0.5} step={0.05} {...bind('light_harmonizer_ambient_bias', 0.0)} />
              <Slider label="Eye specular catchlight restoration" min={0} max={1} step={0.05} {...bind('light_harmonizer_eye_specular', 0.8)} />
              <Slider label="Dynamic shadow casting" min={0} max={1} step={0.05} {...bind('light_harmonizer_shadow_occlusion', 0.6)} />
              <Slider label="Specular highlight recovery" min={0} max={1} step={0.05} {...bind('specular_highlight_recovery', 0.0)} />
              <Slider label="Ambient shadow & SH match" min={0} max={1} step={0.05} {...bind('ambient_shadow_match', 0.0)} />
              <Slider label="Sub-dermal warmth & halation" min={0} max={1} step={0.05} {...bind('subdermal_warmth_match', 0.0)} />
            </FilterSection>
          </div>
        )}
        {/* Not a backend setting and not searchable by the settings filter: its own search box lives inside. */}
        {tab === 'shortcuts' && !flat && <KeyboardShortcutsTab />}
      </div>


      {/* Floating Sticky Action Dock — the ONLY place these two actions live.
          The dock follows the page, so a second static copy at the bottom (and
          a third in the header) just gave the same button three times. */}
      {/* The remapper saves as you go; "Apply Settings" would be a button that does nothing there. */}
      {!(tab === 'shortcuts' && !flat) && (
      <div className="sticky bottom-6 right-6 z-40 flex justify-end pointer-events-none">
        <div className="pointer-events-auto flex items-center gap-2 p-2 rounded-2xl bg-black/80 backdrop-blur-xl border border-white/15 shadow-2xl">
          <button
            type="button"
            onClick={apply}
            className="px-4 py-2 rounded-xl bg-[var(--accent)] hover:brightness-110 text-white font-bold text-xs shadow-lg transition-transform active:scale-95 flex items-center gap-1.5"
          >
            Apply Settings
          </button>
          <button
            type="button"
            onClick={cleanTemp}
            className="px-3 py-2 rounded-xl bg-white/10 hover:bg-white/20 text-white/80 font-bold text-xs transition-colors"
            title="Clean loaded media"
          >
            Clean
          </button>
        </div>
      </div>
      )}

      <ThemeStudio
        open={studio.open}
        initial={studio.initial}
        customThemes={customThemes}
        onClose={() => setStudio({ open: false, initial: null })}
        onSave={saveTheme}
        onDelete={deleteTheme}
      />
    </div>
  );
}
