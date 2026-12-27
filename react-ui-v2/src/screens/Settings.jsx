import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Search, RotateCcw, SlidersHorizontal, HardDrive, Cpu, Loader2, Gauge, GitCompare, Download, Upload, PanelLeftClose, PanelLeftOpen, Save, Undo2, X, Filter } from 'lucide-react';
import { getJSON } from '@engine/api';
import schema from '@schema';
import { useStudio } from '../engine/studio';
import { Panel, SplitText } from '../fx/effects';
import { Switch, notify } from '../ui/controls';
import { StoragePanel, SystemPanels } from './System';
import TuningPanels from './Tuning';
import { SplitPane } from './b/Splitter';
import { confirmFirst } from '../engine/ask';
import { boolPref, writePref } from './b/prefs';
import { useDraft } from './b/draft';
import { Hi, RestartBadge, DiffTable, ImportPreview } from './b/SettingsExtras';
import { currentOf, differsFromDefault, diffRows, exportDoc, matches, needsRestart, parseImport, sameValue, showValue } from './b/settingsModel';

// ── Settings: every setting the engine exposes, rendered from its own schema ──
// app/settings.schema.json is generated from app/settings.py (the single source for a setting), so a
// setting added there appears here with its label, section and type. Choices come from /api/meta.
// Edits are staged until the engine accepts a patch to /api/settings. "Apply as I change" sends
// the same patch after a short pause instead of waiting for Save.

const CHOICES = {
  swap_model: 'swap_models', selected_enhancer: 'enhancers', recognizer: 'recognizers', provider: 'providers',
  trt_precision: 'trt_precisions', process_priority: 'priorities',
  // The settings are output_*; `video_codec`, `video_format`, `image_format` and `encoder_preset` do not
  // exist, so these four rendered as free-text boxes where a typo was saved as the codec.
  output_video_codec: 'video_codecs', output_video_format: 'video_formats', output_image_format: 'image_formats',
  perf_encoder_preset: 'encoder_presets',
};
// A `tristate` ROOP_* flag takes auto / on / off (settings.apply_env: on -> 1, off -> 0, else untouched).
const TRISTATE = ['auto', 'on', 'off'];
// Settings whose values the engine does not send with the metadata, and what the values mean.
const OPTIONS = {
  tracking_engine: ['samurai_sentry_tapnext', 'classic'],
  tracking_speed_mode: ['off', 'adaptive_fast', 'full_shot', 'ultra'],
  temporal_smoother_mode: ['bidirectional_rts', 'causal'],
  // Not offered: sam2.1_hiera_small (its weights do not ship) and flow nvof (needs a CUDA build of OpenCV). Both still work from config.yaml.
  sam2_tracker_model: ['sam2.1_hiera_tiny', 'off'],
  flow_backend: ['neuflow_v2', 'cv', 'torch', 'auto'],
  // depth_anything_v2 is left out for the same reason: no weights ship.
  occlusion_depth_backend: ['auto', 'geometry', 'off'],
};
const HELP = {
  tracking_engine: 'samurai_sentry_tapnext follows people through covers, blur and hugs, and places every swapped face from the frames before and after it. classic is the older frame-by-frame tracking; the settings that then do nothing are hidden.',
  tracking_speed_mode: 'adaptive_fast: 24 face points on covered or lost faces (not turns, jumps, or blur alone), and SAM 2 where someone comes near a swapped face or the finder lost it. full_shot: every frame, much slower. ultra: all signs (including turns, jumps, and blur) with a wider view around the face, slower there, needs about 3.1 GB of free video memory. off: neither.',
  temporal_smoother_mode: 'bidirectional_rts smooths each shot forward and backward, so the swap does not trail a fast head. causal only changes the filter of the first scan; the final placement is still smoothed both ways.',
  sam2_tracker_model: 'off: people are not followed, so nobody found that way is cut out of a swap. A separate mask engine still works.',
  occlusion_gated_identity: 'A covered, blurred, turned-away (over 55 degrees) or overlapping face stays swapped while it is on the track it was followed on, even if it does not look like itself on that frame. A track that jumps to the wrong person can therefore stay wrong until the face is clear.',
  bystander_foreground_cutout: 'Cuts people who are not swapped out of a swap they stand in front of. It does not see hands or objects, and does nothing while following people is off.',
  occlusion_safe_color_lock: 'Has no effect with the RealityUX mask engine and multiband blending, which match colour themselves.',
  source_angle_hysteresis_deg: 'How far the head must turn before another source photo is used. 0 turns it off.',
  flow_backend: 'What carries a face the finder lost. neuflow_v2 is a GPU model that needs its approved weights; without them the CPU method cv does it and the log says so. torch is the same method as cv on the graphics card and was much slower in our test. auto takes the first one that can run.',
  occlusion_gap_bridge_max: 'The longest stretch, in frames, a fully hidden face keeps its track and source.',
  occlusion_depth_backend: 'How the paint order of touching faces is judged. off: by size on screen.',
  occlusion_seam_ema_alpha: 'Weight of the current frame at a layer edge. Lower is smoother; 0 turns it off.',
  restore_original_mouth: 'The same setting as Studio → Audio & mouth → Mouth mode, which also sets lip-sync. Change it there.',
};
const choicesFor = (item, meta) => {
  if (OPTIONS[item.key]) return OPTIONS[item.key];
  if (CHOICES[item.key] && Array.isArray(meta?.[CHOICES[item.key]])) return meta[CHOICES[item.key]];
  if (item.type === 'str' && (item.env?.kind === 'tristate' || item.env?.kind === 'tristate_on')) return TRISTATE;
  return null;
};

// Gradio-only (app/ui is frozen) or read by nothing on the React path. The keys stay in settings.py.
const LEGACY_HIDDEN = new Set(['server_name', 'server_port', 'use_os_temp_folder', 'output_show_video']);
// Under tracking_engine = classic the engine ignores these, so they are hidden rather than shown as live controls.
// Same list as tracking_config.current(). flow_backend is not in it: the pre-pass uses it with either engine.
const TRACKING_CHILDREN = new Set(['tracking_speed_mode', 'temporal_smoother_mode', 'sam2_tracker_model', 'occlusion_gated_identity',
  'bystander_foreground_cutout', 'contact_zorder_solver', 'occlusion_safe_color_lock', 'velocity_matched_motion_blur',
  'continuous_enhancer_attenuation', 'source_angle_hysteresis_deg']);
// Collapsed behind an "Advanced / Developer" disclosure: whole sections, then single keys inside a section.
const ADVANCED_SECTIONS = new Set(['Advanced performance']);
const ADVANCED_KEYS = new Set(['swap_quantization', 'occlusion_soft_nms', 'occlusion_gap_bridge_max', 'occlusion_weighted_alignment',
  'occlusion_crop_fill', 'occlusion_rgba_layers', 'occlusion_depth_backend', 'occlusion_pose_emb_interp', 'occlusion_damped_enhance', 'occlusion_seam_ema_alpha']);
// Also set on another screen: listed once in a collapsed panel, each row naming where its main control is.
const ALSO_ELSEWHERE = {
  swap_model: 'Studio · Pipeline', selected_enhancer: 'Studio · Pipeline', face_detector_threshold: 'Studio · Look',
  recognizer: 'Models', provider: 'Models', trt_precision: 'Models',
  face_detector_nms: 'Studio · Fine-tune', detector_scale_pyramid: 'Studio · A-tier', prepass_landmark_filter: 'Studio · A-tier',
  temporal_smart_skip: 'Studio · Fine-tune', identity_confidence_threshold: 'Studio · Fine-tune',
  enable_xseg_occlusion: 'Studio · Fine-tune', occlusion_erosion: 'Studio · Fine-tune', mouth_open_threshold: 'Studio · Fine-tune',
  restore_original_mouth: 'Studio · Audio & mouth (Mouth mode)',
  light_harmonizer: 'Studio · Fine-tune', light_harmonizer_key_intensity: 'Studio · Fine-tune', light_harmonizer_ambient_bias: 'Studio · Fine-tune',
  light_harmonizer_eye_specular: 'Studio · Fine-tune', light_harmonizer_shadow_occlusion: 'Studio · Fine-tune',
  specular_highlight_recovery: 'Studio · Fine-tune', ambient_shadow_match: 'Studio · Fine-tune', subdermal_warmth_match: 'Studio · Fine-tune',
  output_video_format: 'Studio · Output', output_video_codec: 'Studio · Output', output_image_format: 'Studio · Output',
  video_quality: 'Studio · Output', output_template: 'Studio · Output', clear_output: 'Studio · Run',
};

export const UI_SETTINGS = (() => {
  const all = schema.settings || {};
  const order = schema.ui_order || [];
  return order.filter((k) => all[k]?.ui && !LEGACY_HIDDEN.has(k)).map((k) => ({ key: k, ...all[k], label: all[k].ui.label, section: all[k].ui.section }));
})();

const SCHEMA_DEFAULTS = Object.fromEntries(UI_SETTINGS.filter((i) => i.default !== undefined).map((i) => [i.key, i.default]));
const SECTIONS = Array.from(new Set(UI_SETTINGS.map((i) => i.section)));

function Control({ item, value, meta, onChange, q }) {
  const id = `set-${item.key}`;
  const choices = choicesFor(item, meta);
  const text = <Hi text={item.label} q={q} />;
  const help = HELP[item.key] && <p id={`${id}-help`} className="mt-1 text-[11.5px] text-[var(--fg-dim)]">{HELP[item.key]}</p>;
  if (item.type === 'bool') return <div><Switch label={text} checked={!!value} onChange={onChange} />{help}</div>;
  const label = <label className="field-label" htmlFor={id}>{text}</label>;
  if (choices) {
    return (
      <div>{label}
        <select id={id} className="select" aria-describedby={HELP[item.key] && `${id}-help`} value={value ?? ''} onChange={(e) => onChange(e.target.value)}>
          {!choices.map(String).includes(String(value ?? '')) && <option value={value ?? ''}>{String(value ?? '—')}</option>}
          {choices.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
        {help}
      </div>
    );
  }
  if (item.type === 'float' || item.type === 'int') {
    const isUnit = item.type === 'float' && typeof item.default === 'number' && item.default >= 0 && item.default <= 1 && (value == null || (value >= 0 && value <= 1));
    if (isUnit) {
      const v = Number(value ?? item.default ?? 0);
      return (
        <div>
          <div className="flex items-baseline justify-between">{label}<span className="font-mono text-[11.5px] text-[var(--accent-2)] tnum">{v.toFixed(2)}</span></div>
          <input id={id} type="range" className="range" min={0} max={1} step={0.01} value={v} style={{ '--fill': `${v * 100}%` }} aria-describedby={HELP[item.key] && `${id}-help`} onChange={(e) => onChange(Number(e.target.value))} />
          {help}
        </div>
      );
    }
    return (
      <div>{label}
        <input id={id} type="number" className="input tnum" aria-describedby={HELP[item.key] && `${id}-help`} min={item.minimum} max={item.maximum} step={item.step ?? (item.type === 'int' ? 1 : 0.01)} value={value ?? ''}
          onChange={(e) => { const n = e.target.value === '' ? null : Number(e.target.value); if (n === null || Number.isFinite(n)) onChange(item.type === 'int' && n !== null ? Math.round(n) : n); }} />
        {help}
      </div>
    );
  }
  if (item.type === 'list' || item.type === 'dict') {
    return <div>{label}<div className="rounded-lg border border-[var(--rule)] bg-black/40 px-2 py-1.5 font-mono text-[11px] text-[var(--fg-dim)]">{JSON.stringify(value ?? item.default ?? null)}</div></div>;
  }
  return <div>{label}<input id={id} className="input" value={value ?? ''} onChange={(e) => onChange(e.target.value)} /></div>;
}

// A closed-by-default disclosure. It opens while a search or the Changed filter is on, so a match is never hidden in it.
function Disclosure({ id, label, count, forced, children }) {
  const [open, setOpen] = useState(false);
  return (
    <details className="mt-1" open={forced || open} onToggle={(e) => setOpen(e.currentTarget.open)} data-testid={`settings-disclosure-${id}`}>
      <summary className="cursor-pointer text-[12px] font-semibold text-white">{label} <span className="font-mono text-[var(--fg-faint)]">· {count}</span></summary>
      <div className="mt-3 space-y-3">{children}</div>
    </details>
  );
}

// Reset every setting this screen shows to what a fresh install on THIS machine would start with
// (GET /api/settings/defaults loads a throwaway Settings from a missing file; some defaults, such as
// max_threads, are derived from the hardware). One confirmed patch; nothing else is touched.
async function resetAll() {
  const defaults = await getJSON('/api/settings/defaults');
  if (!defaults || !Object.keys(defaults).length) throw new Error('The engine did not send this machine’s defaults');
  const { settings: saved, setSettings } = useStudio.getState();
  const { draft, drop } = useDraft.getState();
  const patch = {};
  const affected = UI_SETTINGS.filter((i) => {
    if (!Object.prototype.hasOwnProperty.call(defaults, i.key)) return false;
    if (!sameValue(saved[i.key], defaults[i.key])) patch[i.key] = defaults[i.key];
    return i.key in patch || !sameValue(currentOf(i.key, saved, draft), defaults[i.key]);
  });
  const n = affected.length;
  if (!n) { notify('Every setting is already at its default', 'info'); return; }
  const facts = [affected.slice(0, 12).map((i) => i.label).join(', ') + (n > 12 ? ` and ${n - 12} more` : '')];
  if (!await confirmFirst({ title: `Reset ${n} setting${n === 1 ? '' : 's'} to the defaults for this machine?`, facts, verb: 'Reset' })) return;
  await whileSaving(async () => {
    if (Object.keys(patch).length) await setSettings(patch, { confirm: true });
    drop(affected.map((i) => i.key));
    notify(`Reset ${n} setting${n === 1 ? '' : 's'} to default`);
  });
}

let autoSaveTimer;

async function whileSaving(fn) {
  const { saving } = useDraft.getState();
  if (saving || !useStudio.getState().settings) return;
  clearTimeout(autoSaveTimer);
  useDraft.setState({ saving: true });
  try { await fn(); }
  catch (e) { notify(`Saving settings failed: ${e.message}`, 'error'); }
  finally { useDraft.setState({ saving: false }); }
}

const saveDraft = (announce = true) => whileSaving(async () => {
  const { settings: saved, setSettings } = useStudio.getState();
  const { draft, clear } = useDraft.getState();
  const patch = Object.fromEntries(Object.entries(draft).filter(([k, v]) => !sameValue(v, saved[k])));
  const n = Object.keys(patch).length;
  if (!n) return;
  await setSettings(patch, { confirm: true });
  clear();
  const restart = UI_SETTINGS.filter((i) => i.key in patch && needsRestart(i));
  if (announce || restart.length) {
    notify(`Saved ${n} setting${n === 1 ? '' : 's'}${restart.length ? `; restart the app to apply ${restart.map((i) => i.label).slice(0, 3).join(', ')}${restart.length > 3 ? '…' : ''}` : ''}`, restart.length ? 'info' : 'success');
  }
});

const isTyping = (t) => !!t && (t.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(t.tagName));

function EngineSettings({ focus }) {
  const settings = useStudio((s) => s.settings);
  const saved = settings || {};
  const meta = useStudio((s) => s.meta);
  const saving = useDraft((s) => s.saving);
  const draft = useDraft((s) => s.draft);
  const [q, setQ] = useState(focus.q);
  const [section, setSection] = useState('All');
  const [changedOnly, setChangedOnly] = useState(false);
  const [view, setView] = useState('edit');
  const [rail, setRail] = useState(() => boolPref('settings.rail', true));
  const [auto, setAuto] = useState(() => boolPref('settings.auto', false));
  const [defaults, setDefaults] = useState(null);
  const [imp, setImp] = useState(null);
  const search = useRef(null);
  const fileInput = useRef(null);

  useEffect(() => { getJSON('/api/settings/defaults').then((d) => setDefaults(d && Object.keys(d).length ? d : null)).catch(() => setDefaults(null)); }, []);
  // The machine's own defaults where the engine gave them, the schema's static ones otherwise.
  const defMap = useMemo(() => ({ ...SCHEMA_DEFAULTS, ...defaults }), [defaults]);

  const cur = (k) => currentOf(k, saved, draft);
  const isStaged = (k) => Object.prototype.hasOwnProperty.call(draft, k) && !sameValue(draft[k], saved[k]);
  const dirtyKeys = Object.keys(draft).filter(isStaged);
  const isChanged = (i) => differsFromDefault(i, cur(i.key), defMap) || isStaged(i.key);

  const classicTracking = cur('tracking_engine') === 'classic';
  const shown = UI_SETTINGS.filter((i) => !(classicTracking && TRACKING_CHILDREN.has(i.key)));
  const items = shown.filter((i) => (section === 'All' || i.section === section) && matches(i, q) && (!changedOnly || isChanged(i)));
  const grouped = items.filter((i) => !ALSO_ELSEWHERE[i.key]).reduce((acc, i) => { (acc[i.section] ||= []).push(i); return acc; }, {});
  const elsewhere = items.filter((i) => ALSO_ELSEWHERE[i.key]);
  const forceOpen = !!q || changedOnly;
  const stats = useMemo(() => {
    const out = {};
    shown.forEach((i) => {
      const o = (out[i.section] ||= { count: 0, changed: 0 });
      o.count += 1;
      if (isChanged(i)) o.changed += 1;
    });
    return out;
  }, [saved, draft, defMap]); // eslint-disable-line react-hooks/exhaustive-deps
  const totalChanged = Object.values(stats).reduce((n, s) => n + s.changed, 0);

  const apply = (patch) => {
    if (!Object.keys(patch).length) return;
    useDraft.getState().stage(patch, saved);
    if (auto) {
      clearTimeout(autoSaveTimer);
      autoSaveTimer = setTimeout(() => saveDraft(false), 450);
    }
  };
  const edit = (key, v) => apply({ [key]: v });
  const toDefault = (item) => apply({ [item.key]: defMap[item.key] });
  const revert = (item) => useDraft.getState().drop(item.key);
  const resetSection = async (sec) => {
    const patch = {};
    shown.filter((i) => i.section === sec && !ALSO_ELSEWHERE[i.key] && differsFromDefault(i, cur(i.key), defMap)).forEach((i) => { patch[i.key] = defMap[i.key]; });
    const n = Object.keys(patch).length;
    if (!n || (auto && !await confirmFirst({ title: `Reset ${n} setting${n === 1 ? '' : 's'} in “${sec}” to the default for this machine?`, verb: 'Reset' }))) return;
    apply(patch);
    if (!auto) notify(`Staged ${n} reset${n === 1 ? '' : 's'} in ${sec}: press Save to keep them`, 'info');
  };

  const discard = () => {
    clearTimeout(autoSaveTimer);
    useDraft.getState().clear();
    notify('Discarded the unsaved changes', 'info');
  };

  // `#/settings?q=blend` (or a palette link while Settings is open): fill the search, jump to the first match.
  useEffect(() => {
    if (!focus.n) return undefined;
    setQ(focus.q); setSection('All'); setChangedOnly(false); setView('edit');
    if (!focus.q) return undefined;
    let flash;
    const t = setTimeout(() => {
      const row = document.querySelector('[data-testid="settings-engine"] [data-sb-row]');
      if (!row) return;
      row.scrollIntoView({ block: 'center', behavior: 'smooth' });
      row.classList.add('sb-flash');
      flash = setTimeout(() => row.classList.remove('sb-flash'), 1900);
    }, 120);
    return () => { clearTimeout(t); clearTimeout(flash); };
  }, [focus.n, focus.q]);

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === '/' && !e.ctrlKey && !e.metaKey && !e.altKey && !isTyping(e.target)) { e.preventDefault(); search.current?.focus(); }
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); saveDraft(); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, []);

  const toggleRail = () => { writePref('settings.rail', !rail); setRail(!rail); };
  const toggleAuto = () => {
    writePref('settings.auto', !auto);
    // Switching to save-as-you-go with edits staged: send them now rather than strand them.
    if (auto) clearTimeout(autoSaveTimer);
    else if (dirtyKeys.length) saveDraft();
    setAuto(!auto);
  };

  const onFile = async (e) => {
    const f = e.target.files?.[0]; e.target.value = '';
    if (!f) return;
    if (f.size > 2 * 1048576) { setImp({ filename: f.name, result: { error: 'That file is too large to be a settings export.' } }); return; }
    const text = await f.text();
    setImp({ filename: f.name, result: parseImport(text, UI_SETTINGS, cur, (i) => choicesFor(i, meta), schema.schema_version) });
  };
  const applyImport = () => {
    const patch = {};
    imp.result.changes.forEach((c) => { patch[c.item.key] = c.to; });
    apply(patch);
    if (!auto) notify(`Staged ${imp.result.changes.length} imported settings: review them, then Save`, 'info');
    setImp(null);
  };
  const exportJson = () => {
    const doc = exportDoc(UI_SETTINGS, Object.fromEntries(UI_SETTINGS.map((i) => [i.key, cur(i.key)])), schema.schema_version);
    const url = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2)], { type: 'application/json' }));
    const a = document.createElement('a');
    a.href = url; a.download = `roop-settings-${new Date().toISOString().slice(0, 10)}.json`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    notify(`Exported ${UI_SETTINGS.length} settings`);
  };

  const onRailKey = (e) => {
    if (e.key !== 'ArrowDown' && e.key !== 'ArrowUp') return;
    const tabs = Array.from(e.currentTarget.querySelectorAll('[role=tab]'));
    const i = tabs.indexOf(document.activeElement);
    if (i < 0) return;
    e.preventDefault();
    tabs[(i + (e.key === 'ArrowDown' ? 1 : tabs.length - 1)) % tabs.length].focus();
  };
  const renderRow = (item) => {
    const value = cur(item.key);
    const off = differsFromDefault(item, value, defMap);
    const staged = dirtyKeys.includes(item.key);
    return (
      <div key={item.key} data-sb-row={item.key} className={`sb-row ${off || staged ? 'sb-changed' : ''}`}>
        <Control item={item} value={value} meta={meta} q={q} onChange={(v) => edit(item.key, v)} />
        {ALSO_ELSEWHERE[item.key] && <p className="mt-1 text-[11px] text-[var(--fg-faint)]">Also set in {ALSO_ELSEWHERE[item.key]}.</p>}
        {(off || staged || needsRestart(item)) && (
          <div className="sb-flags">
            {staged && <span className="badge badge-accent !text-[10px]">unsaved</span>}
            {needsRestart(item) && <RestartBadge />}
            {off && (
              <button type="button" className="sb-reset" title={`Reset to default (${showValue(defMap[item.key])})`} aria-label={`Reset ${item.label}`} onClick={() => toDefault(item)}>
                <RotateCcw size={11} /> default {showValue(defMap[item.key])}
              </button>
            )}
            {staged && <button type="button" className="sb-reset" aria-label={`Revert ${item.label} to the saved value`} onClick={() => revert(item)}><Undo2 size={11} /> saved {showValue(saved[item.key])}</button>}
          </div>
        )}
      </div>
    );
  };
  const railTabs = ['All', ...SECTIONS];
  const rowsForDiff = view === 'diff' ? diffRows(items, defMap, saved, draft) : [];
  const restartDirty = dirtyKeys.filter((k) => UI_SETTINGS.some((i) => i.key === k && needsRestart(i))).length;

  return (
    <fieldset className="min-w-0 space-y-3 border-0 p-0" disabled={saving || !settings} data-testid="settings-engine">
      {!settings && <div className="rounded-xl border border-[color-mix(in_oklab,var(--warn)_35%,transparent)] px-3 py-2 text-[12.5px] text-[var(--warn)]" role="status">The engine has not sent its settings yet. Nothing can be saved until it answers.</div>}
      <div className="flex flex-wrap items-end gap-2">
        <p className="min-w-[200px] flex-1 text-[13px] text-[var(--fg-dim)]">{shown.length} engine settings, from the engine's own schema. {auto ? 'Changes save as you make them.' : 'Edits are staged until you press Save.'}</p>
        <label className="relative">
          <span className="sr-only">Search settings</span>
          <Search size={14} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--fg-faint)]" />
          <input ref={search} className="input !h-9 w-72 max-w-full pl-8 pr-8" placeholder="Search settings (e.g. thread, nvenc)  ·  /" value={q}
            onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => { if (e.key === 'Escape') { setQ(''); e.currentTarget.blur(); } }} data-testid="settings-search" />
          {q && <button type="button" className="absolute right-1.5 top-1/2 grid h-6 w-6 -translate-y-1/2 place-items-center rounded-md text-[var(--fg-faint)] hover:text-white" aria-label="Clear search" onClick={() => { setQ(''); search.current?.focus(); }}><X size={13} /></button>}
        </label>
        <button type="button" className={`chip !h-9 px-3 ${changedOnly ? 'on' : ''}`} aria-pressed={changedOnly} onClick={() => setChangedOnly((v) => !v)} data-testid="settings-changed-filter" title="Only settings that differ from this machine's default, or are staged">
          <Filter size={12} /> Changed{totalChanged ? <b>{totalChanged}</b> : null}
        </button>
        <div className="flex gap-1" role="radiogroup" aria-label="View">
          <button type="button" role="radio" aria-checked={view === 'edit'} className={`chip !h-9 px-3 ${view === 'edit' ? 'on' : ''}`} onClick={() => setView('edit')}><SlidersHorizontal size={12} /> Edit</button>
          <button type="button" role="radio" aria-checked={view === 'diff'} className={`chip !h-9 px-3 ${view === 'diff' ? 'on' : ''}`} onClick={() => setView('diff')} data-testid="settings-view-diff"><GitCompare size={12} /> Diff</button>
        </div>
        <button type="button" className={`chip !h-9 px-3 ${auto ? 'on' : ''}`} aria-pressed={auto} onClick={toggleAuto} data-testid="settings-auto" title="Save each change straight away instead of staging it behind the Save bar">Apply as I change</button>
        <button type="button" className="btn !h-9" onClick={() => fileInput.current?.click()} data-testid="settings-import-btn"><Upload size={14} /> Import</button>
        <button type="button" className="btn !h-9" onClick={exportJson} data-testid="settings-export"><Download size={14} /> Export</button>
        <input ref={fileInput} type="file" accept="application/json,.json" className="hidden" onChange={onFile} aria-label="Import settings file" />
        <button type="button" className="btn !h-9" data-testid="settings-reset-all" onClick={() => resetAll().catch((e) => notify(`Resetting settings failed: ${e.message}`, 'error'))}>
          <RotateCcw size={14} /> Reset all
        </button>
      </div>
      {imp && <ImportPreview result={imp.result} filename={imp.filename} onApply={applyImport} onCancel={() => setImp(null)} />}

      <SplitPane id="settings-rail" initial={216} min={150} max={340} collapsed={!rail} label="Resize the section list">
        <nav className="sb-rail" aria-label="Setting sections">
          <button type="button" className="btn btn-ghost btn-sm mb-1 w-full justify-start" onClick={toggleRail} aria-expanded={rail} aria-label={rail ? 'Collapse the section list' : 'Expand the section list'} data-testid="settings-rail-toggle">
            {rail ? <PanelLeftClose size={14} /> : <PanelLeftOpen size={14} />}{rail && ' Sections'}
          </button>
          <div role="tablist" aria-label="Sections" aria-orientation="vertical" className="sb-rail-list" onKeyDown={onRailKey}>
            {railTabs.map((s) => {
              const st = s === 'All' ? { count: shown.length, changed: totalChanged } : stats[s];
              return (
                <button key={s} type="button" role="tab" aria-selected={section === s} tabIndex={section === s ? 0 : -1} title={s}
                  className={`sb-rail-item ${section === s ? 'on' : ''}`} onClick={() => setSection(s)}>
                  <span className="sb-rail-name">{rail ? s : s.slice(0, 2)}</span>
                  {/* "changed / total": the two numbers used to sit side by side and read as one ("1685" for 16 of 85). */}
                  {rail && <span className="sb-rail-count" title={st?.changed ? `${st.changed} of ${st.count} changed from the default` : `${st?.count ?? 0} settings`}>
                    {st?.changed ? <><b>{st.changed}</b>/</> : null}{st?.count}
                  </span>}
                </button>
              );
            })}
          </div>
        </nav>

        <div className="min-w-0 space-y-3">
          {classicTracking && <p className="text-[12px] text-[var(--fg-dim)]" role="note">Tracking is classic, so the tracking-only settings are hidden. Set tracking_engine to samurai_sentry_tapnext to show them.</p>}
          {view === 'diff' ? (
            <Panel title="Default · saved · current" accent={`${rowsForDiff.length} differ`} data-testid="settings-diff-panel">
              {!defaults && <p className="mb-2 text-[11.5px] text-[var(--warn)]">This machine's defaults did not load; the schema's static defaults are used, so derived settings (such as threads) may read as changed.</p>}
              <DiffTable rows={rowsForDiff} q={q} onToDefault={toDefault} onRevert={revert} />
            </Panel>
          ) : (
            <div className="columns-1 gap-3 min-[1500px]:columns-2 min-[2300px]:columns-3">
              {Object.entries(grouped).map(([sec, list]) => {
                const changedHere = list.filter(isChanged).length;
                const main = list.filter((i) => !ADVANCED_SECTIONS.has(sec) && !ADVANCED_KEYS.has(i.key));
                const advanced = list.filter((i) => ADVANCED_SECTIONS.has(sec) || ADVANCED_KEYS.has(i.key));
                return (
                  <Panel key={sec} title={sec} accent={`${list.length}`} className="mb-3 break-inside-avoid"
                    actions={changedHere > 0 && <button type="button" className="btn btn-ghost btn-sm" onClick={() => resetSection(sec)} aria-label={`Reset section ${sec}`} data-testid="settings-reset-section"><RotateCcw size={12} /> Reset section</button>}>
                    <div className="space-y-3">
                      {main.map(renderRow)}
                      {advanced.length > 0 && (
                        <Disclosure id={`advanced-${sec.replace(/\W+/g, '-')}`} label="Advanced / Developer" count={advanced.length} forced={forceOpen}>
                          {advanced.map(renderRow)}
                        </Disclosure>
                      )}
                    </div>
                  </Panel>
                );
              })}
              {elsewhere.length > 0 && (
                <Panel title="Also in Studio & Models" accent={`${elsewhere.length}`} className="mb-3 break-inside-avoid" data-testid="settings-elsewhere">
                  <Disclosure id="elsewhere" label="Show these settings" count={elsewhere.length} forced={forceOpen}>
                    {elsewhere.map(renderRow)}
                  </Disclosure>
                </Panel>
              )}
            </div>
          )}
          {view === 'edit' && !items.length && (
            <div className="py-10 text-center text-[var(--fg-dim)]" role="status">
              {changedOnly && !q ? 'No setting differs from this machine’s default.' : <>No setting matches “{q}”.</>}
              {(q || changedOnly) && <div className="mt-2"><button type="button" className="btn btn-sm" onClick={() => { setQ(''); setChangedOnly(false); setSection('All'); }}>Clear filters</button></div>}
            </div>
          )}
        </div>
      </SplitPane>

      {dirtyKeys.length > 0 && (
        <div className="sb-savebar" role="region" aria-label="Unsaved settings" data-testid="settings-savebar">
          <span className="font-semibold text-white" aria-live="polite"><b className="tnum text-[var(--accent)]">{dirtyKeys.length}</b> unsaved change{dirtyKeys.length === 1 ? '' : 's'}</span>
          {restartDirty > 0 && <span className="badge badge-warn !text-[10.5px]">{restartDirty} need an app restart</span>}
          <span className="ml-auto flex flex-wrap items-center gap-2">
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => setView('diff')}><GitCompare size={13} /> Review</button>
            <button type="button" className="btn btn-sm" onClick={discard} data-testid="settings-discard"><Undo2 size={13} /> Discard</button>
            <button type="button" className="btn btn-primary btn-sm" onClick={() => saveDraft()} data-testid="settings-save" title="Ctrl+S">{saving ? <Loader2 size={13} className="animate-spin" /> : <Save size={13} />} {saving ? 'Saving…' : 'Save'}</button>
          </span>
        </div>
      )}
    </fieldset>
  );
}

const TABS = [
  { id: 'engine', label: 'Engine settings', icon: SlidersHorizontal },
  { id: 'storage', label: 'Storage', icon: HardDrive },
  { id: 'tuning', label: 'Tuning', icon: Gauge },
  { id: 'system', label: 'System', icon: Cpu },
];

// #/settings?tab=tuning&q=blend
function settingsLocation() {
  const params = new URLSearchParams(window.location.hash.split('?')[1] || '');
  const q = params.get('q') || '';
  const requested = params.get('tab');
  return { tab: TABS.some((t) => t.id === requested) ? requested : 'engine', q };
}

export default function Settings() {
  const [location, setLocation] = useState(() => {
    const { tab, q } = settingsLocation();
    return { tab, q, n: q ? 1 : 0 };
  });
  const { tab } = location;
  useEffect(() => {
    const onHash = () => setLocation((prev) => ({ ...settingsLocation(), n: prev.n + 1 }));
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  const selectTab = (id) => {
    const hash = id === 'engine' ? '#/settings' : `#/settings?tab=${id}`;
    if (window.location.hash !== hash) window.location.hash = hash;
  };
  const onTabKey = (e) => {
    if (e.key !== 'ArrowRight' && e.key !== 'ArrowLeft') return;
    const i = TABS.findIndex((t) => t.id === tab);
    const next = TABS[(i + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length];
    e.preventDefault();
    selectTab(next.id);
    requestAnimationFrame(() => document.querySelector(`[data-testid="settings-tab-${next.id}"]`)?.focus());
  };
  return (
    <div className="mx-auto max-w-[1700px] space-y-3" data-testid="settings">
      <div className="flex flex-wrap items-end gap-3">
        <h1 className="text-2xl font-semibold tracking-tight"><SplitText text="Settings" className="gradient-text" /></h1>
        <div className="ml-auto flex flex-wrap gap-1.5" role="tablist" aria-label="Settings pages" onKeyDown={onTabKey}>
          {TABS.map((t) => (
            <button key={t.id} type="button" role="tab" aria-selected={tab === t.id} tabIndex={tab === t.id ? 0 : -1} className={`chip !h-8 ${tab === t.id ? 'on' : ''}`}
              onClick={() => selectTab(t.id)} data-testid={`settings-tab-${t.id}`}><t.icon size={13} /> {t.label}</button>
          ))}
        </div>
      </div>
      {tab === 'engine' && <EngineSettings focus={location} />}
      {tab === 'storage' && <StoragePanel />}
      {tab === 'tuning' && <TuningPanels />}
      {tab === 'system' && <SystemPanels />}
    </div>
  );
}
