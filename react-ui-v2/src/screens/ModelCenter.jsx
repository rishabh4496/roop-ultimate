import React, { useEffect, useMemo, useState } from 'react';
import { CircleCheck, CircleHelp, CircleX, Loader2, RefreshCw, TriangleAlert } from 'lucide-react';
import { getJSON } from '@engine/api';
import { useStudio } from '../engine/studio';
import { Panel } from '../fx/effects';
import { formatBytes } from './System';
import { SearchBox } from './a/Controls';
import { useEngines } from './engineInventory';
import { joinCapabilities, RIGHTS_TEXT } from './modelCapability';

// Model Center: one read-only answer to "what can this PC run, and why not the rest". It downloads nothing and re-hashes nothing;
// Refresh reads the engine's status again. Choosing a model is done on the Models screen and in the Studio.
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

export default function ModelCenter() {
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
    <div className="mx-auto max-w-[1400px] space-y-3" data-testid="model-center">
      <div className="flex flex-wrap items-end gap-3">
        <div className="min-w-0 flex-1">
          <h1 className="text-2xl font-semibold tracking-tight">Model Center</h1>
          <p className="text-[13px] text-[var(--fg-dim)]">What this PC can run, and why not the rest. Nothing is downloaded from here.</p>
        </div>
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
