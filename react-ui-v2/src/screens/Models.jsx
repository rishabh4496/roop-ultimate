import React, { useEffect, useMemo, useState } from 'react';
import { Cpu, ShieldCheck, ShieldAlert, Download, Wand2, Layers, Crosshair, Sparkles, ScanFace, Palette, Maximize, Zap, Loader2, AudioLines, RefreshCw, Copy, Search, X, CircleCheck, CircleHelp, CircleX, TriangleAlert } from 'lucide-react';
import { getJSON } from '@engine/api';
import { swapperLabel } from '@engine/components/faceswap/pipelineRules.js';
import { useStudio } from '../engine/studio';
import { Panel, SplitText } from '../fx/effects';
import { notify } from '../ui/controls';
import { RecognitionPanel, TrtCachePanel } from './Tuning';
import { DfmPanel, HelperStatusCards } from './ModelExtras';
import { formatBytes } from './System';
import { SplitPane } from './b/Splitter';
import { copyText } from './b/clipboard';
import { useEngines } from './engineInventory';
import { choiceState, fileState, joinCapabilities, RIGHTS_TEXT } from './modelCapability';
import { SearchBox } from './a/Controls';

// ── Models: every model family the engine offers, and what is on disk ──────
// The lists are /api/meta's (so a model the engine adds appears here without a UI change); each
// card sets the setting that selects it. Integrity is /api/models/integrity: every manifest file,
// verified by hash, downloading, missing or corrupt. The engine verifies at start-up and exposes
// no route that re-runs it, so "Refresh" re-reads the engine's status rather than re-hashing.

const FAMILIES = [
  { key: 'swap_model', list: 'swap_models', title: 'Swapper', icon: Wand2, label: swapperLabel, hint: 'Who the face becomes. realswap pairs hyperswap and hififace per face pose.' },
  { key: 'selected_enhancer', list: 'enhancers', title: 'Restorer', icon: Sparkles, hint: 'Face restoration after the swap.' },
  { key: 'mask_engine', list: 'mask_engines', title: 'Mask', icon: Layers, hint: 'What protects hair, hands and occluders.' },
  { key: 'mask_engine_2', list: 'mask_engines', title: 'Second mask', icon: Layers, hint: 'Combined with the first.' },
  { key: 'detector_engine', list: 'detector_engines', title: 'Detector', icon: Crosshair, hint: 'Finds the faces.' },
  { key: 'recognizer', list: 'recognizers', title: 'Render recognizer', icon: ScanFace, hint: 'Matches identities during renders.' },
  { key: 'lipsync_model', list: 'lipsync_models', title: 'Lip-sync model', icon: AudioLines, hint: 'Used when Audio-driven sync is selected in Studio.' },
  { key: 'restoration_mode', list: 'restoration_modes', title: 'Restoration mode', icon: Sparkles },
  { key: 'subsample_upscale', list: 'upscale', title: 'Swap resolution', icon: Maximize },
  { key: 'color_transfer_mode', list: 'color_transfer_modes', title: 'Colour match', icon: Palette },
  { key: 'sam2_model_size', list: 'sam2_model_sizes', title: 'SAM 2 size', icon: Layers },
];

const STATUS = {
  ok: ['badge-ok', 'verified'], verifying: ['badge-accent', 'verifying'], downloading: ['badge-accent', 'downloading'],
  pending: ['badge-dim', 'waiting'], missing: ['badge-warn', 'missing'], corrupt: ['badge-danger', 'failed check'],
  blocked: ['badge-warn', 'licence not approved'],
};
const ATTENTION = ['missing', 'corrupt', 'blocked'];
const BUSY = ['verifying', 'downloading', 'pending'];

// The folder the engine keeps models in is <app>/models (routes_recognition.models_dir); the manifest
// names each file relative to it.
const modelPath = (file) => `models/${file}`;

// What /api/meta says about how the chosen provider was admitted on THIS device; every line is a field it sends.
function compatRows(meta) {
  const ps = meta.provider_status || {};
  const pick = (a, b) => (a !== undefined ? a : b);
  const requested = pick(meta.requested_provider, ps.requested);
  const admitted = pick(meta.admitted_provider, ps.admitted);
  const active = pick(meta.active_provider, ps.active);
  const trtAvail = pick(meta.tensorrt_available, ps.tensorrt_available);
  const trtAllowed = pick(meta.tensorrt_allowed, ps.tensorrt_allowed);
  const usable = pick(meta.tensorrt_session_usable, ps.tensorrt_session_usable);
  const sub7 = pick(meta.is_sub_7gb_gpu, ps.is_sub_7gb_gpu);
  const small = pick(meta.allow_small_gpu_trt, ps.allow_small_gpu_trt);
  const reason = pick(meta.degradation_reason, ps.degradation_reason);
  const stage = pick(meta.degradation_stage, ps.degradation_stage);
  const yn = (v) => (v === undefined || v === null ? '—' : v ? 'yes' : 'no');
  return {
    active,
    degraded: ps.degraded ?? (!!reason || (requested === 'tensorrt' && active !== 'tensorrt')),
    reason: reason ? `${reason}${stage ? ` (${stage})` : ''}` : '',
    rows: [
      ['Requested → admitted → running', [requested, admitted, active].map((v) => v ?? '—').join(' → ')],
      ['TensorRT installed', yn(trtAvail)],
      ['TensorRT admitted for this GPU', yn(trtAllowed)],
      ['TensorRT session usable', yn(usable)],
      ['GPU under 7 GB VRAM', sub7 === undefined ? '—' : `${yn(sub7)}${sub7 ? ` · small-GPU TensorRT override ${small ? 'on' : 'off'}` : ''}`],
    ].filter(([, v]) => v !== '—' && v !== '— → — → —'),
  };
}

function CompatPanel({ meta }) {
  const c = useMemo(() => compatRows(meta), [meta]);
  if (!c.rows.length && !c.reason) return null;
  const tone = c.degraded ? 'degraded' : c.active ? 'as requested' : 'running provider unknown';
  return (
    <Panel title="Compatibility" accent={tone} data-testid="models-compat">
      {c.degraded
        ? <div className="mb-2 flex items-start gap-2 text-[12.5px] text-[var(--warn)]" role="status"><TriangleAlert size={14} className="mt-0.5 shrink-0" /> {c.reason || 'The running provider is not the one requested.'}</div>
        : c.active && <div className="mb-2 flex items-center gap-2 text-[12.5px] text-[var(--ok)]"><CircleCheck size={14} /> No provider fallback reported.</div>}
      {c.rows.map(([k, v]) => (
        <div key={k} className="flex items-baseline justify-between gap-3 border-b border-[var(--rule)] py-1.5 last:border-0">
          <span className="text-[12px] text-[var(--fg-dim)]">{k}</span><span className="font-mono text-[11.5px] text-white">{v}</span>
        </div>
      ))}
      <p className="mt-2 text-[11px] text-[var(--fg-faint)]">Provider and TensorRT precision are read when the app starts: change them in the Execution card, then restart.</p>
    </Panel>
  );
}

function HealthStrip({ integrity, files }) {
  const count = (st) => files.filter((f) => f.status === st).length;
  const ok = count('ok');
  const attention = files.filter((f) => ATTENTION.includes(f.status));
  const requiredBad = attention.filter((f) => f.required).length;
  const busy = files.filter((f) => BUSY.includes(f.status)).length;
  const disk = files.filter((f) => f.status === 'ok').reduce((n, f) => n + (Number(f.bytes_total) || 0), 0);
  const tone = requiredBad ? 'var(--danger)' : attention.length ? 'var(--warn)' : busy ? 'var(--accent-2)' : 'var(--ok)';
  const word = !files.length ? 'no model list yet' : requiredBad ? `${requiredBad} required model${requiredBad === 1 ? '' : 's'} can’t be used` : attention.length ? `${attention.length} optional file${attention.length === 1 ? '' : 's'} need attention` : busy ? 'checking model files' : 'every model verified';
  const pct = integrity?.download_percent;
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-2 rounded-2xl border border-[var(--rule)] bg-black/30 px-4 py-2.5" data-testid="models-health" role="status">
      <span className="flex items-center gap-2 text-[13px] font-semibold" style={{ color: tone }}>
        {busy ? <Loader2 size={15} className="animate-spin" /> : requiredBad || attention.length ? <ShieldAlert size={16} /> : <ShieldCheck size={16} />} {word}
      </span>
      {files.length > 0 && (
        <span className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11.5px] text-[var(--fg-dim)]">
          <span><b className="text-white">{ok}</b>/{files.length} verified</span>
          {busy > 0 && <span><b className="text-white">{busy}</b> in progress</span>}
          {attention.length > 0 && <span style={{ color: 'var(--warn)' }}><b>{attention.length}</b> need attention</span>}
          <span>{formatBytes(disk)} verified on disk</span>
          {integrity?.phase && <span>phase <b className="text-white">{integrity.phase}</b></span>}
        </span>
      )}
      {pct != null && <div className="bar min-w-[160px] flex-1" aria-label={`Download ${Math.round(pct)}%`}><i style={{ width: `${Math.min(100, pct)}%` }} /></div>}
    </div>
  );
}

// ── Readiness (the former Model Center screen): what this PC can run, and why not the rest ──
// Nothing is downloaded from here; Refresh reads the engine's status again. Choosing a model is done in the Models tab and the Studio.
const STATE = {
  ready: { Icon: CircleCheck, text: 'ready', color: 'var(--ok)' },
  unavailable: { Icon: CircleX, text: 'cannot run', color: 'var(--danger)' },
  unknown: { Icon: CircleHelp, text: 'not checked', color: 'var(--fg-dim)' },
};
// The list compares sizes; the engine compares the hash when it loads the file.
const FILE_TEXT = { ready: 'on disk, right size', missing: 'not on disk', corrupt: 'on disk, wrong size', blocked: 'on disk' };

function State({ state }) {
  const s = STATE[state] || STATE.unknown;
  return <span className="mc-state" style={{ color: s.color }}><s.Icon size={13} aria-hidden="true" /> {s.text}</span>;
}

function Choice({ o, selected }) {
  const head = (
    <>
      <span className="min-w-0 flex-1 truncate text-white" title={o.name}>{o.name}{selected && <span className="badge badge-accent ml-2">selected</span>}</span>
      <State state={o.state} />
    </>
  );
  return (
    <li className="mc-choice" data-state={o.state}>
      {o.files.length ? (
        <details>
          <summary>{head}</summary>
          <ul className="mc-files">
            {o.files.map((f) => (
              <li key={f.file}>
                <span className="selectable break-all text-[var(--fg)]">{f.file}</span>
                <span>{FILE_TEXT[f.state] || f.state} · {RIGHTS_TEXT[f.rights] || RIGHTS_TEXT.BLOCKED}</span>
                {f.sha256 && <span className="selectable break-all">sha256 {f.sha256}</span>}
              </li>
            ))}
          </ul>
        </details>
      ) : <div className="mc-row">{head}</div>}
      {o.state !== 'ready' && o.reason && <p className="mc-why">{o.reason}</p>}
    </li>
  );
}

function Readiness() {
  const meta = useStudio((s) => s.meta) || {};
  const settings = useStudio((s) => s.settings) || {};
  const [revision, setRevision] = useState(0);
  const [read, setRead] = useState({ integrity: null, helpers: [], signing: null });
  const [error, setError] = useState('');
  const [query, setQuery] = useState('');
  const [only, setOnly] = useState('all');
  const engines = useEngines(revision);
  useEffect(() => {
    let alive = true;
    Promise.all([
      getJSON('/api/models/integrity', { timeout: 6000 }), getJSON('/api/models/helpers', { timeout: 15000 }),
      getJSON('/api/provenance/receipt', { timeout: 6000 }).catch(() => ({ status: 'unknown', reason: 'the engine did not say whether it can sign an output' })),
    ])
      .then(([integrity, h, signing]) => { if (alive) { setRead({ integrity, helpers: h?.helpers || [], signing }); setError(''); } })
      .catch((e) => { if (alive) setError(e.message); });
    return () => { alive = false; };
  }, [revision]);
  const { integrity, helpers, signing } = read;
  const cap = useMemo(() => joinCapabilities({ meta, settings, integrity, helpers, engines, signing }), [meta, settings, integrity, helpers, engines, signing]);
  const verified = (integrity?.files || []).filter((f) => f.integrity_status === 'verified' || f.status === 'ok');
  const diskBytes = verified.reduce((n, f) => n + (Number(f.bytes_total) || 0), 0);
  const stopped = cap.setup.filter((s) => s.state === 'unavailable').length;
  const q = query.trim().toLowerCase();
  const families = cap.families
    .map((f) => ({ ...f, total: f.options.length, ready: f.options.filter((o) => o.state === 'ready').length,
      options: f.options.filter((o) => (only === 'all' || o.state === only) && (!q || `${f.title} ${o.name} ${o.files.map((x) => x.file).join(' ')}`.toLowerCase().includes(q))) }))
    .filter((f) => f.options.length);
  const allReady = cap.setup.length > 0 && cap.setup.every((s) => s.state === 'ready');
  const headline = stopped ? `${stopped} part${stopped === 1 ? '' : 's'} of your current setup cannot run`
    : allReady ? 'Everything your current setup needs is installed' : 'Your current setup is not fully checked';

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-end gap-3">
        <p className="min-w-0 flex-1 text-[13px] text-[var(--fg-dim)]">What this PC can run, and why not the rest. Nothing is downloaded from here.</p>
        <button type="button" className="btn" onClick={() => setRevision((n) => n + 1)} title="Read the engine's status again. Files are hashed when the engine starts."><RefreshCw size={14} /> Refresh status</button>
      </div>
      {error && <p className="text-[12px] text-[var(--danger)]" role="alert">Model status unavailable: {error}</p>}

      <div className="grid gap-3 lg:grid-cols-[minmax(0,1.4fr)_minmax(0,1fr)]">
        <Panel title="Your current setup" data-testid="model-center-setup">
          <div className="mb-2 flex items-center gap-2 text-[14px] font-semibold" role="status" style={{ color: stopped ? 'var(--danger)' : allReady ? 'var(--ok)' : 'var(--warn)' }}>
            {stopped ? <TriangleAlert size={16} aria-hidden="true" /> : engines || error ? <CircleCheck size={16} aria-hidden="true" /> : <Loader2 size={16} className="animate-spin" aria-hidden="true" />} {headline}
          </div>
          <ul>
            {cap.setup.map((s) => (
              <li key={s.key} className="mc-choice" data-state={s.state}>
                <div className="mc-row"><span className="w-36 shrink-0 text-[var(--fg-dim)]">{s.title}</span><span className="min-w-0 flex-1 truncate text-white" title={s.name}>{s.name}</span><State state={s.state} /></div>
                {s.state !== 'ready' && s.reason && <p className="mc-why">{s.reason}</p>}
              </li>
            ))}
          </ul>
        </Panel>
        <div className="space-y-3">
          <Panel title="Provider" accent={cap.provider.active || 'unknown'} data-testid="model-center-providers">
            <dl className="mc-facts">
              {[['Asked for', cap.provider.requested], ['Allowed on this GPU', cap.provider.admitted], ['Running now', cap.provider.active]].map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v || 'unknown'}</dd></div>)}
            </dl>
            {cap.provider.reason && <p className="mc-why">Not running as asked: {cap.provider.reason}</p>}
            {cap.provider.restart && <p className="mc-why">{settings.provider} is saved. Restart the app to use it.</p>}
          </Panel>
          <Panel title="Files" accent={cap.checked ? `${verified.length} verified · ${formatBytes(diskBytes)}` : 'checking'} data-testid="model-center-blocked">
            {cap.blocked.length === 0 && <p className="text-[12px] text-[var(--fg-dim)]">{cap.checked ? 'Every required file can be used.' : 'The engine is still checking the files.'}</p>}
            {cap.blocked.map((b) => <div key={b.file} className="mc-choice"><div className="break-all font-mono text-[12px] text-white">{b.file}</div><p className="mc-why">{b.reason}</p></div>)}
          </Panel>
          {cap.helpers.length > 0 && (
            <Panel title="Helpers" accent={`${cap.helpers.filter((h) => h.ready).length}/${cap.helpers.length} ready`} data-testid="model-center-helpers">
              {cap.helpers.map((h) => <div key={h.id} className="mc-row mc-choice"><span className="flex-1">{h.title}</span><span style={{ color: h.ready ? 'var(--ok)' : 'var(--warn)' }}>{h.ready ? 'ready' : 'not on disk'}</span></div>)}
            </Panel>
          )}
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <SearchBox value={query} onChange={setQuery} label="Find a model or file" placeholder="Find a model or file" className="w-64" />
        <div className="flex gap-1" role="group" aria-label="Show">
          {[['all', 'All'], ['ready', 'Ready'], ['unavailable', 'Cannot run'], ['unknown', 'Not checked']].map(([v, l]) => (
            <button key={v} type="button" className={`chip !h-8 ${only === v ? 'on' : ''}`} aria-pressed={only === v} onClick={() => setOnly(v)}>{l}</button>
          ))}
        </div>
      </div>
      <div className="grid gap-3 md:grid-cols-2">
        {families.map((f) => (
          <Panel key={f.key} title={f.title} accent={`${f.ready}/${f.total} ready`} data-testid={`model-center-${f.key}`}>
            <ul>{f.options.map((o) => <Choice key={o.name} o={o} selected={f.selected === o.name} />)}</ul>
          </Panel>
        ))}
      </div>
      {!families.length && <p className="py-6 text-center text-[13px] text-[var(--fg-dim)]" role="status">{cap.families.length ? 'No model matches.' : 'The engine has not sent its model lists yet.'}</p>}
    </div>
  );
}

// #/models?tab=readiness, and the old #/model-center route (kept for bookmarks and the M key), open the Readiness tab.
const tabFromHash = () => {
  const hash = window.location.hash || '';
  return hash.startsWith('#/model-center') || new URLSearchParams(hash.split('?')[1] || '').get('tab') === 'readiness' ? 'readiness' : 'models';
};

export default function Models() {
  const meta = useStudio((s) => s.meta) || {};
  const [tab, setTab] = useState(tabFromHash);
  useEffect(() => {
    const onHash = () => setTab(tabFromHash());
    window.addEventListener('hashchange', onHash);
    return () => window.removeEventListener('hashchange', onHash);
  }, []);
  return (
    <div className="mx-auto max-w-[1700px] space-y-3" data-testid="models">
      <div className="flex flex-wrap items-end gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight"><SplitText text="Models" className="gradient-text" /></h1>
          <p className="text-[13px] text-[var(--fg-dim)]">Choose the models used by the engine. Missing models are not fetched during startup or rendering; files must be installed and verified before use.</p>
        </div>
        <div className="ml-auto flex flex-wrap gap-2">
          <span className="chip"><Cpu size={12} /> running provider <b>{meta.active_provider || meta.provider_status?.active || '—'}</b></span>
          <span className="chip"><Zap size={12} /> TensorRT <b>{meta.tensorrt_active ? 'active' : meta.tensorrt_available ? 'available' : meta.tensorrt_available === false ? 'off' : '—'}</b></span>
          {meta.degradation_reason && <span className="badge badge-warn">{meta.degradation_reason}</span>}
        </div>
      </div>
      <div className="flex flex-wrap gap-1.5" role="tablist" aria-label="Models pages">
        {[['models', 'Models'], ['readiness', 'Readiness']].map(([id, label]) => (
          <button key={id} type="button" role="tab" aria-selected={tab === id} tabIndex={tab === id ? 0 : -1} className={`chip !h-8 ${tab === id ? 'on' : ''}`}
            onClick={() => { window.location.hash = id === 'readiness' ? '#/models?tab=readiness' : '#/models'; }} data-testid={`models-tab-${id}`}>{label}</button>
        ))}
      </div>
      {tab === 'readiness' ? <div className="space-y-3" data-testid="model-center"><Readiness /></div> : <ModelChooser />}
    </div>
  );
}

// The Models tab: the family choosers, the Execution card, and what is on disk.
function ModelChooser() {
  const meta = useStudio((s) => s.meta) || {};
  const settings = useStudio((s) => s.settings) || {};
  const setSettings = useStudio((s) => s.setSettings);
  const [saving, setSaving] = useState(false);
  const [integrity, setIntegrity] = useState(null);
  const [revision, setRevision] = useState(0);
  const [fileQuery, setFileQuery] = useState('');
  const [familyFilter, setFamilyFilter] = useState('all');
  const [stateFilter, setStateFilter] = useState('all');
  const [modelQuery, setModelQuery] = useState('');
  useEffect(() => {
    let alive = true;
    let timer = null;
    const poll = async () => {
      try {
        const snap = await getJSON('/api/models/integrity', { timeout: 6000 });
        if (!alive) return;
        setIntegrity(snap);
        if (snap.busy) timer = setTimeout(poll, 800);
      } catch (error) {
        if (alive) setIntegrity({ phase: 'unavailable', files: [], message: error.message });
      }
    };
    poll();
    return () => { alive = false; clearTimeout(timer); };
  }, [revision]);
  const engines = useEngines(revision);
  const files = useMemo(() => (integrity?.files || []).map((f) => ({ ...f, status: fileState(f) })), [integrity]);
  const families = useMemo(() => {
    const m = new Map();
    files.forEach((f) => { const k = f.family || 'other'; m.set(k, (m.get(k) || 0) + 1); });
    return Array.from(m.entries()).sort((a, b) => a[0].localeCompare(b[0]));
  }, [files]);
  const needle = fileQuery.trim().toLowerCase();
  const visibleFiles = files.filter((f) => `${f.file} ${f.family || ''}`.toLowerCase().includes(needle)
    && (familyFilter === 'all' || (f.family || 'other') === familyFilter)
    && (stateFilter === 'all' || (stateFilter === 'attention' ? ATTENTION.includes(f.status) : stateFilter === 'busy' ? BUSY.includes(f.status) : f.status === stateFilter)));
  const okCount = files.filter((f) => f.status === 'ok').length;
  const mq = modelQuery.trim().toLowerCase();
  const shown = FAMILIES.filter((f) => Array.isArray(meta[f.list]) && meta[f.list].length);

  const select = async (key, value, message) => {
    if (saving || value === settings[key]) return;
    setSaving(true);
    try {
      await setSettings({ [key]: value }, { confirm: true });
      if (message) notify(message, 'info');
      if (key === 'provider') {
        try { useStudio.setState({ meta: await getJSON('/api/meta') }); }
        catch (e) { notify(`Could not refresh provider status: ${e.message}`, 'warn'); }
      }
    } catch (e) { notify(`Saving settings failed: ${e.message}`, 'error'); }
    finally { setSaving(false); }
  };

  const copy = async (file) => { notify((await copyText(modelPath(file))) ? `Copied ${modelPath(file)}` : 'Could not copy: select the path and copy it', 'info'); };

  return (
    <div className="space-y-3">
      <HealthStrip integrity={integrity} files={files} />

      <HelperStatusCards />

      <SplitPane id="models" initial={760} min={420} max={1200} label="Resize the model choices and the on-disk list">
        <div className="min-w-0 space-y-3">
          <label className="relative block">
            <span className="sr-only">Find a model</span>
            <Search size={14} className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 text-[var(--fg-faint)]" />
            <input className="input pl-8 pr-8" type="search" placeholder="Find a model (e.g. hyperswap, xseg)" value={modelQuery} onChange={(e) => setModelQuery(e.target.value)} data-testid="models-find" />
            {modelQuery && <button type="button" className="absolute right-1.5 top-1/2 grid h-6 w-6 -translate-y-1/2 place-items-center rounded-md text-[var(--fg-faint)] hover:text-white" aria-label="Clear the model search" onClick={() => setModelQuery('')}><X size={13} /></button>}
          </label>
          <div className="grid grid-cols-1 gap-3 min-[1500px]:grid-cols-2">
            {shown.map((f) => {
              const label = f.label || String;
              const list = meta[f.list].filter((m) => !mq || `${m} ${label(m)}`.toLowerCase().includes(mq));
              if (!list.length) return null;
              return (
                <Panel key={f.key} title={f.title} accent={label(settings[f.key] ?? '—')} data-testid={`family-${f.key}`}>
                  {f.hint && <p className="mb-2 text-[12px] text-[var(--fg-faint)]">{f.hint}</p>}
                  <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3">
                    {list.map((m) => {
                      const on = String(settings[f.key]) === String(m);
                      const can = choiceState(engines, f.key, m);
                      const no = can.state === 'unavailable';
                      return (
                        <button key={m} type="button" aria-pressed={on} aria-disabled={no || undefined} disabled={saving}
                          onClick={() => (no ? notify(`${label(m)} cannot run on this PC: ${can.reason}`, 'warn') : select(f.key, m, `${f.title}: ${label(m)}`))}
                          title={no ? `${m} cannot run here: ${can.reason}` : undefined} data-state={can.state}
                          className={`tile flex items-center gap-2 px-2.5 py-2 text-left ${on ? 'selected beam' : ''}`}>
                          {no ? <TriangleAlert size={14} className="shrink-0 text-[var(--warn)]" /> : <f.icon size={14} className={`shrink-0 ${on ? 'text-[var(--accent)]' : 'text-[var(--fg-faint)]'}`} />}
                          <span className="min-w-0"><span className="block truncate text-[12px] font-medium" title={String(m)}>{label(m)}</span>{no && <span className="block text-[11px] text-[var(--warn)]">cannot run here</span>}</span>
                        </button>
                      );
                    })}
                  </div>
                </Panel>
              );
            })}
            {mq && !shown.some((f) => meta[f.list].some((m) => `${m} ${(f.label || String)(m)}`.toLowerCase().includes(mq))) && <div className="col-span-full py-8 text-center text-[13px] text-[var(--fg-dim)]" role="status">No model matches “{modelQuery}”.</div>}
            {!shown.length && <div className="col-span-full rounded-xl border border-[var(--rule)] p-4 text-center text-[13px] text-[var(--fg-dim)]" role="status">The engine has not sent its model lists yet. They appear here once it answers.</div>}
            <Panel title="Execution" accent="restart to apply provider">
              <div className="grid grid-cols-2 gap-2">
                {(meta.providers || []).map((pv) => (
                  <button key={pv} type="button" aria-pressed={settings.provider === pv} disabled={saving} onClick={() => select('provider', pv, `Provider saved as ${pv}; restart the app to build sessions on it`)}
                    className={`tile px-3 py-2.5 text-left ${settings.provider === pv ? 'selected beam' : ''}`}>
                    <div className="text-[13px] font-semibold uppercase">{pv}</div>
                    <div className="font-mono text-[10.5px] text-[var(--fg-faint)]">{meta.active_provider === pv ? 'active now' : (meta.available_providers || []).includes(pv) ? 'available' : 'not available'}</div>
                  </button>
                ))}
              </div>
              {Array.isArray(meta.trt_precisions) && (
                <div className="mt-3 flex flex-wrap items-center gap-1.5">
                  <span className="text-[12px] text-[var(--fg-dim)]">TensorRT precision</span>
                  {meta.trt_precisions.map((pr) => <button key={pr} type="button" aria-pressed={settings.trt_precision === pr} disabled={saving} className={`chip ${settings.trt_precision === pr ? 'on' : ''}`} onClick={() => select('trt_precision', pr, `TensorRT precision saved as ${pr}; restart the app to apply it`)}>{pr === 'mixed' ? 'Mixed (FP16 + FP32)' : pr.toUpperCase()}</button>)}
                </div>
              )}
            </Panel>
            <DfmPanel />
            <TrtCachePanel />
            <CompatPanel meta={meta} />
            <RecognitionPanel />
          </div>
        </div>

        <Panel title="On disk" accent={integrity?.phase === 'unavailable' ? 'unavailable' : integrity ? `${okCount}/${files.length} verified` : 'checking'} data-testid="integrity" className="min-w-0"
          actions={<>
            {integrity?.busy ? <Loader2 size={15} className="animate-spin text-[var(--accent-2)]" /> : files.length && okCount === files.length ? <ShieldCheck size={16} className="text-[var(--ok)]" /> : <ShieldAlert size={16} className="text-[var(--warn)]" />}
            <button type="button" className="btn btn-ghost btn-sm" onClick={() => setRevision((n) => n + 1)} title="Read the engine's verification status again"><RefreshCw size={13} /> Refresh</button>
          </>}>
          {integrity?.message && <div className="mb-2 text-[12.5px] text-[var(--fg-dim)]">{integrity.message}</div>}
          {!integrity && <div className="bar indeterminate"><i /></div>}
          {integrity?.phase === 'unavailable' && <div className="mb-2 text-[12px] text-[var(--danger)]" role="alert">The engine did not answer, so the models on disk are unknown.</div>}
          {integrity && !files.length && integrity.phase !== 'unavailable' && <div className="text-[12px] text-[var(--fg-dim)]">The engine has not listed any model files yet (it verifies them at start-up).</div>}
          {files.length > 0 && <input className="input mb-2" type="search" aria-label="Filter model files" placeholder="Filter model files" value={fileQuery} onChange={(e) => setFileQuery(e.target.value)} />}
          {files.length > 0 && (
            <div className="mb-2 flex flex-wrap gap-1.5" role="group" aria-label="Filter by family and status">
              <button type="button" className={`chip !h-7 ${familyFilter === 'all' ? 'on' : ''}`} aria-pressed={familyFilter === 'all'} onClick={() => setFamilyFilter('all')}>all families</button>
              {families.map(([fam, n]) => <button key={fam} type="button" className={`chip !h-7 ${familyFilter === fam ? 'on' : ''}`} aria-pressed={familyFilter === fam} onClick={() => setFamilyFilter(familyFilter === fam ? 'all' : fam)}>{fam} <b>{n}</b></button>)}
              <span className="mx-1 w-px self-stretch bg-[var(--rule-strong)]" aria-hidden="true" />
              {[['all', 'any status'], ['attention', 'needs attention'], ['busy', 'in progress'], ['ok', 'verified']].map(([v, l]) => (
                <button key={v} type="button" className={`chip !h-7 ${stateFilter === v ? 'on' : ''}`} aria-pressed={stateFilter === v} onClick={() => setStateFilter(v)}>{l}</button>
              ))}
            </div>
          )}
          {files.length > 0 && !visibleFiles.length && <div className="text-[12px] text-[var(--fg-dim)]">No model files match.</div>}
          {visibleFiles.length > 0 && (
            <div className="grid grid-cols-1 gap-1.5 [&>div]:[content-visibility:auto] [&>div]:[contain-intrinsic-size:auto_78px]">
              {visibleFiles.map((f) => {
                const [tone, word] = STATUS[f.status] || ['badge-dim', f.status];
                const pct = f.bytes_total ? Math.min(1, Math.max(0, (f.bytes_done || 0) / f.bytes_total)) : null;
                return (
                  <div key={f.file} className="rounded-xl border border-[var(--rule)] bg-black/40 px-3 py-2" data-status={f.status}>
                    <div className="flex items-center gap-2">
                      <Download size={13} className="text-[var(--fg-faint)]" />
                      <span className="min-w-0 flex-1 truncate font-mono text-[11.5px] text-white" title={f.file}>{f.file}</span>
                      <span className={`badge ${tone}`}>{word}</span>
                    </div>
                    <div className="mt-1 flex items-center justify-between gap-2 font-mono text-[10.5px] text-[var(--fg-faint)]">
                      <span>{f.family}{f.required ? ' · required' : ' · optional'}{f.admission_status === 'owner_local' ? ' · approved for this PC only' : ''}</span>
                      <span>{f.bytes_total ? formatBytes(f.bytes_total) : ''}</span>
                    </div>
                    <div className="mt-0.5 flex items-center gap-1 font-mono text-[10.5px] text-[var(--fg-faint)]">
                      <span className="selectable min-w-0 flex-1 truncate" title={`${modelPath(f.file)} (relative to the app folder)`}>{modelPath(f.file)}</span>
                      <button type="button" className="grid h-6 w-6 place-items-center rounded-md hover:bg-white/10 hover:text-white" aria-label={`Copy the path of ${f.file}`} title="Copy path" onClick={() => copy(f.file)}><Copy size={12} /></button>
                    </div>
                    {f.status === 'downloading' && pct != null && (
                      <>
                        <div className="bar mt-1.5"><i style={{ width: `${pct * 100}%` }} /></div>
                        <div className="mt-0.5 font-mono text-[10.5px] text-[var(--accent-2)]">{formatBytes(f.bytes_done || 0)} of {formatBytes(f.bytes_total)} · {Math.round(pct * 100)}%</div>
                      </>
                    )}
                    {f.error && <div className="mt-1 break-words text-[11px] text-[var(--danger)]" title={f.error}>{f.error}</div>}
                  </div>
                );
              })}
            </div>
          )}
        </Panel>
      </SplitPane>
    </div>
  );
}
