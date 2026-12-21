import React, { useEffect, useMemo, useState } from 'react';
import { CircleCheck, TriangleAlert, Loader2 } from 'lucide-react';
import { getJSON } from '@engine/api';
import { useStudio } from '../engine/studio';
import { Panel } from '../fx/effects';
import { formatBytes } from './System';
import { joinCapabilities } from './modelCapability';

// Model Center: one read-only join of the engine's capability, settings and on-disk state. It downloads nothing;
// installing is done by the Models screen's existing integrity and helper flows.
export default function ModelCenter() {
  const meta = useStudio((s) => s.meta) || {};
  const settings = useStudio((s) => s.settings) || {};
  const [integrity, setIntegrity] = useState(null);
  const [helpers, setHelpers] = useState([]);
  const [error, setError] = useState('');
  useEffect(() => {
    let alive = true;
    Promise.all([getJSON('/api/models/integrity', { timeout: 6000 }), getJSON('/api/models/helpers', { timeout: 15000 })])
      .then(([snap, h]) => { if (alive) { setIntegrity(snap); setHelpers(h?.helpers || []); } })
      .catch((e) => { if (alive) setError(e.message); });
    return () => { alive = false; };
  }, []);
  const cap = useMemo(() => joinCapabilities({ meta, settings, integrity, helpers }), [meta, settings, integrity, helpers]);
  const verified = (integrity?.files || []).filter((f) => f.status === 'ok');
  const diskBytes = verified.reduce((n, f) => n + (Number(f.bytes_total) || 0), 0);

  return (
    <div className="mx-auto max-w-[1400px] space-y-3" data-testid="model-center">
      <h1 className="text-2xl font-semibold tracking-tight">Model Center</h1>
      <p className="text-[13px] text-[var(--fg-dim)]">What the engine can run, what is selected, and what is verified on disk. Options are listed as the engine offers them; no option is shown as runnable until its files are verified.</p>
      {error && <p className="text-[12px] text-[var(--danger)]" role="alert">Model status unavailable: {error}</p>}
      <div className="flex items-center gap-2 text-[13px]" role="status" style={{ color: cap.ready ? 'var(--ok)' : 'var(--warn)' }}>
        {cap.ready ? <CircleCheck size={15} /> : cap.checked ? <TriangleAlert size={15} /> : <Loader2 size={15} className="animate-spin" />}
        {!cap.checked ? 'Checking model files…' : cap.ready ? 'Required model files verified' : `${cap.blocked.length} required file${cap.blocked.length === 1 ? '' : 's'} blocked`}
        {cap.checked && <span className="font-mono text-[11.5px] text-[var(--fg-dim)]">{verified.length} verified · {formatBytes(diskBytes)}</span>}
      </div>
      <div className="grid gap-3 md:grid-cols-2">
        <Panel title="Blocked files" accent={`${cap.blocked.length}`} data-testid="model-center-blocked">
          {cap.blocked.length === 0 && <p className="text-[12px] text-[var(--fg-dim)]">None. Required files are present and verified.</p>}
          {cap.blocked.map((b) => (
            <div key={b.file} className="flex justify-between gap-2 border-b border-[var(--rule)] py-1.5 last:border-0 text-[12px]">
              <span className="truncate font-mono text-white" title={b.file}>{b.file}</span><span className="text-[var(--danger)]">{b.reason}</span>
            </div>
          ))}
        </Panel>
        <Panel title="Helpers" accent={`${cap.helpers.filter((h) => h.ready).length}/${cap.helpers.length} ready`} data-testid="model-center-helpers">
          {cap.helpers.map((h) => (
            <div key={h.id} className="flex justify-between border-b border-[var(--rule)] py-1.5 last:border-0 text-[12px]">
              <span>{h.title}</span><span style={{ color: h.ready ? 'var(--ok)' : 'var(--warn)' }}>{h.ready ? 'ready' : 'not on disk'}</span>
            </div>
          ))}
        </Panel>
        <Panel title="Providers" accent={cap.providers.find((p) => p.active)?.name || 'unknown'} data-testid="model-center-providers">
          {cap.providers.map((p) => (
            <div key={p.name} className="flex justify-between border-b border-[var(--rule)] py-1.5 last:border-0 text-[12px]">
              <span className="uppercase">{p.name}{p.selected ? ' · selected' : ''}</span>
              <span className="text-[var(--fg-dim)]">{p.active ? 'running' : p.available ? 'available' : 'not available'}</span>
            </div>
          ))}
        </Panel>
        {cap.families.map((f) => (
          <Panel key={f.key} title={f.title} accent={f.selected ?? 'none selected'} data-testid={`model-center-${f.key}`}>
            <div className="flex flex-wrap gap-1.5">
              {f.options.map((o) => <span key={o} className={`chip ${f.selected === o ? 'on' : ''}`}>{o}</span>)}
            </div>
          </Panel>
        ))}
      </div>
    </div>
  );
}
