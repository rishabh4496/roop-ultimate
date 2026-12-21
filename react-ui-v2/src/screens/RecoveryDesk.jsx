// Read-only recovery desk (P5E): lists the renders the engine reports as unfinished, with the engine's own
// resumability verdict and reason. It starts, resumes and deletes nothing; resuming stays on the Projects screen.
import React, { useEffect, useState } from 'react';
import { getJSON } from '@engine/api';
import { Panel } from '../fx/effects';
import { ago } from './a/format';

const UNFINISHED = ['RECOVERABLE', 'INTERRUPTED', 'PAUSED'];

// Keeps the unfinished rows of a GET /api/projects reply (fields as checkpoints.summarize writes them).
export function unfinishedRows(payload) {
  return Array.isArray(payload?.projects) ? payload.projects.filter((p) => UNFINISHED.includes(p?.state)) : [];
}

export default function RecoveryDesk() {
  const [rows, setRows] = useState(null);   // null while the first answer is pending
  const [error, setError] = useState('');
  useEffect(() => {
    let live = true;
    getJSON('/api/projects', { timeout: 30000 })
      .then((r) => {
        if (!live) return;
        setRows(unfinishedRows(r));
        setError('');
      })
      .catch((e) => { if (live) { setRows([]); setError(e.message || 'the engine did not answer'); } });
    return () => { live = false; };
  }, []);

  const body = () => {
    if (rows === null) return <p className="text-[12px] text-[var(--fg-faint)]">Checking recorded renders…</p>;
    if (error) return <p className="text-[12px] text-[var(--warn)]" role="status">Recovery status unavailable: {error}.</p>;
    if (!rows.length) return <p className="text-[12px] text-[var(--fg-dim)]">No interrupted, recoverable or paused renders are recorded.</p>;
    return (
      <ul className="space-y-1 font-mono text-[11px]">
        {rows.map((p) => (
          <li key={p.id} className="flex flex-wrap justify-between gap-3 border-b border-[var(--rule)] py-1 last:border-0">
            <span className="min-w-0 truncate text-[var(--fg)]" title={p.name}>{p.name || p.id}</span>
            <span className="shrink-0 text-[var(--fg-faint)]">
              {p.state} · {p.recoverable ? 'resumable' : 'not resumable'}
              {p.safe_frame != null ? ` · safe frame ${p.safe_frame}` : ''}
              {p.updated_at ? ` · ${ago(p.updated_at)}` : ''}
            </span>
            {(!p.recoverable && ((p.validation_errors || []).join('; ') || p.error)) && (
              <span className="w-full text-[var(--warn)]">{(p.validation_errors || []).join('; ') || p.error}</span>
            )}
          </li>
        ))}
      </ul>
    );
  };

  return (
    <Panel title="Recovery desk" accent={rows ? `${rows.length} unfinished` : 'checking'} data-testid="recovery-desk">
      <p className="mb-2 text-[12px] text-[var(--fg-dim)]">Read-only. To resume a render, use the Projects screen.</p>
      {body()}
    </Panel>
  );
}
