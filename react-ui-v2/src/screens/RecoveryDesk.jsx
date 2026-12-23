// Renders that stopped before the end, where the user looks for their files. Shown only when there are any. Checking, loading and
// resuming one is done in Projects, on the History screen.
import React, { useEffect, useState } from 'react';
import { FolderClock } from 'lucide-react';
import { getJSON } from '@engine/api';
import { Panel } from '../fx/effects';
import { ago } from './a/format';

const UNFINISHED = ['RECOVERABLE', 'INTERRUPTED', 'PAUSED'];

// Keeps the unfinished rows of a GET /api/projects reply (fields as checkpoints.summarize writes them).
export function unfinishedRows(payload) {
  return Array.isArray(payload?.projects) ? payload.projects.filter((p) => UNFINISHED.includes(p?.state)) : [];
}

export default function RecoveryDesk({ processing }) {
  const [rows, setRows] = useState([]);
  const [error, setError] = useState('');
  useEffect(() => {
    if (processing) return undefined;
    let live = true;
    getJSON('/api/projects', { timeout: 30000 })
      .then((r) => { if (live) { setRows(unfinishedRows(r)); setError(''); } })
      .catch((e) => { if (live) setError(e.message || 'the engine did not answer'); });
    return () => { live = false; };
  }, [processing]);
  if (processing || (!rows.length && !error)) return null;
  const can = rows.filter((p) => p.recoverable).length;
  return (
    <Panel title="Unfinished renders" accent={error ? 'unknown' : `${rows.length} · ${can} can be resumed`} data-testid="recovery-desk"
      actions={<a className="btn btn-sm" href="#/history"><FolderClock size={13} /> Open Projects</a>}>
      {error && <p className="text-[12px] text-[var(--warn)]" role="status">Could not read the unfinished renders: {error}.</p>}
      <ul>
        {rows.slice(0, 3).map((p) => {
          const why = (p.validation_errors || []).join('; ') || p.error;
          return (
            <li key={p.id} className="mc-choice">
              <div className="mc-row"><span className="min-w-0 flex-1 truncate text-white" title={p.name}>{p.name || p.id}</span>
                <span className="shrink-0 text-[var(--fg-dim)]">{p.recoverable ? `can be resumed${p.next_frame != null ? ` from frame ${p.next_frame}` : ''}` : 'cannot be resumed'}{p.updated_at ? ` · ${ago(p.updated_at)}` : ''}</span></div>
              {!p.recoverable && why && <p className="mc-why">{why}</p>}
            </li>
          );
        })}
      </ul>
      {rows.length > 3 && <p className="mt-1 text-[12px] text-[var(--fg-dim)]">and {rows.length - 3} more in Projects.</p>}
    </Panel>
  );
}
