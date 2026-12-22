// Slice files whose split render is no longer in the queue (app/routes_queue.py): nothing in the app can
// join them any more, so the Outputs screen offers to delete them. Hidden when there are none.
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Loader2, Trash2 } from 'lucide-react';
import { getJSON, postJSON } from '@engine/api';
import { Panel } from '../fx/effects';
import { notify } from '../ui/controls';
import { askFirst } from '../ui/TwoStep';
import { formatBytes } from './System';
import { ago } from './a/format';

export default function OrphanSegments() {
  const [rows, setRows] = useState([]);
  const [busy, setBusy] = useState(false);
  const rowsNow = useRef(rows);
  rowsNow.current = rows;
  const load = useCallback(() => getJSON('/api/queue/segments/orphans', { timeout: 15000 })
    .then((r) => setRows(Array.isArray(r?.orphans) ? r.orphans : [])).catch(() => setRows([])), []);
  useEffect(() => { load(); }, [load]);
  if (!rows.length) return null;
  const total = rows.reduce((n, r) => n + (r.bytes || 0), 0);

  const remove = () => askFirst({
    title: `Delete ${rows.length} leftover slice folder${rows.length === 1 ? '' : 's'}?`,
    facts: [`${formatBytes(total)} on disk`, 'Their renders are no longer in the queue, so they cannot be joined from the app.', 'This cannot be undone.'],
    verb: 'Delete',
    digest: () => JSON.stringify(rowsNow.current.map((r) => [r.name, r.bytes, r.files])),
    run: deleteAll,
  });
  const deleteAll = async () => {
    setBusy(true);
    try {
      const r = await postJSON('/api/queue/segments/orphans/delete', { names: rows.map((x) => x.name) }, { timeout: 60000 });
      setRows(r?.orphans || []);
      notify(`Deleted ${r?.removed?.length || 0} slice folder(s)${r?.failed?.length ? `, ${r.failed.length} still in use` : ''}`);
    } finally { setBusy(false); }
  };

  return (
    <Panel title="Leftover slice files" accent={formatBytes(total)} data-testid="orphan-segments">
      <p className="mb-2 text-[12px] text-[var(--fg-dim)]">Slices in <span className="font-mono">.segments/</span> whose split render has been removed from the queue.</p>
      <ul className="space-y-1 font-mono text-[11px]">
        {rows.map((r) => (
          <li key={r.name} className="flex justify-between gap-3 border-b border-[var(--rule)] py-1 last:border-0">
            <span className="min-w-0 truncate text-[var(--fg)]" title={r.name}>{r.name}</span>
            <span className="shrink-0 text-[var(--fg-faint)]">{r.files} file{r.files === 1 ? '' : 's'} · {formatBytes(r.bytes)} · {ago(r.modified)}</span>
          </li>
        ))}
      </ul>
      <button type="button" className="btn btn-danger btn-sm mt-2" disabled={busy} onClick={remove} data-testid="orphan-delete">
        {busy ? <Loader2 size={12} className="animate-spin" /> : <Trash2 size={12} />} Delete leftover slices
      </button>
    </Panel>
  );
}
