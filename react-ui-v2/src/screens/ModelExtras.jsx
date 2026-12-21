// Models screen additions: DeepFaceLab .dfm browse / import / select, and the on-disk status of the
// LivePortrait, XSeg and BiSeNet helper models (app/routes_dfm.py).
import React, { useCallback, useEffect, useRef, useState } from 'react';
import { CircleCheck, TriangleAlert, Upload, Loader2, RefreshCw, UserRound } from 'lucide-react';
import { getJSON, postFile } from '@engine/api';
import { useStudio } from '../engine/studio';
import { Panel } from '../fx/effects';
import { notify } from '../ui/controls';
import { formatBytes } from './System';

export function DfmPanel() {
  const current = useStudio((s) => s.settings?.swap_model);
  const setSettings = useStudio((s) => s.setSettings);
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const input = useRef(null);

  const load = useCallback(async () => {
    try { setData(await getJSON('/api/models/dfm', { timeout: 15000 })); setError(''); }
    catch (e) { setError(e.message); }
  }, []);
  useEffect(() => { load(); }, [load]);

  const importFile = async (e) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setBusy(true);
    try {
      const r = await postFile('/api/models/dfm/import', file, null, { timeout: 0 });
      notify(`Imported DFM model ${r.name} (${r.size}px)`);
      await load();
      // The swapper lists come from /api/meta: re-read it so the Studio offers the new model.
      useStudio.setState({ meta: await getJSON('/api/meta') });
    } catch (err) { notify(err.message, 'error'); } finally { setBusy(false); }
  };

  const models = data?.models || [];
  return (
    <Panel title="DFM models" accent={data ? `${models.length} installed` : 'checking'} data-testid="dfm-panel"
      actions={<button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Re-read the DFM folder" title="Refresh" onClick={load}><RefreshCw size={13} /></button>}>
      <p className="mb-2 text-[12px] text-[var(--fg-faint)]">DeepFaceLab models: each one carries its own identity, so the source face is not used while one is selected.</p>
      {error && <p className="mb-2 text-[12px] text-[var(--danger)]" role="alert">{error}</p>}
      <div className="grid grid-cols-2 gap-1.5">
        {models.map((m) => {
          const on = current === m.key;
          return (
            <button key={m.key} type="button" aria-pressed={on} className={`tile flex items-center gap-2 px-2.5 py-2 text-left ${on ? 'selected beam' : ''}`}
              data-testid={`dfm-${m.name}`} onClick={() => { setSettings({ swap_model: m.key }); notify(`Swapper: ${m.name} (DFM)`, 'info'); }}>
              <UserRound size={14} className={on ? 'text-[var(--accent)]' : 'text-[var(--fg-faint)]'} />
              <span className="min-w-0 flex-1 truncate text-[12px] font-medium" title={m.key}>{m.name}</span>
              <span className="font-mono text-[10.5px] text-[var(--fg-faint)]">{formatBytes(m.bytes)}</span>
            </button>
          );
        })}
      </div>
      {data && !models.length && <p className="text-[12px] text-[var(--fg-dim)]" role="status">No DFM models installed.</p>}
      <input ref={input} type="file" accept=".dfm" hidden aria-label="DFM model file" onChange={importFile} data-testid="dfm-file" />
      <button type="button" className="btn btn-sm mt-2" disabled={busy} onClick={() => input.current?.click()} data-testid="dfm-import">
        {busy ? <Loader2 size={12} className="animate-spin" /> : <Upload size={12} />} {busy ? 'Importing…' : 'Import .dfm file'}
      </button>
    </Panel>
  );
}

export function HelperStatusCards() {
  const [helpers, setHelpers] = useState(null);
  const [error, setError] = useState('');
  useEffect(() => {
    let alive = true;
    getJSON('/api/models/helpers', { timeout: 15000 })
      .then((r) => { if (alive) setHelpers(r?.helpers || []); })
      .catch((e) => { if (alive) setError(e.message); });
    return () => { alive = false; };
  }, []);
  if (error) return <p className="text-[12px] text-[var(--danger)]" role="alert">Helper model status: {error}</p>;
  if (!helpers) return <div className="bar indeterminate"><i /></div>;
  return (
    <div className="grid gap-3 md:grid-cols-3" data-testid="helper-status">
      {helpers.map((h) => {
        const present = h.files.filter((f) => f.present);
        const bytes = present.reduce((n, f) => n + f.bytes, 0);
        const missing = h.files.filter((f) => !f.present);
        return (
          <Panel key={h.id} title={h.title} accent={h.ready ? 'ready' : 'missing'} data-testid={`helper-${h.id}`}>
            <div className="flex items-center gap-2 text-[12.5px]" style={{ color: h.ready ? 'var(--ok)' : 'var(--warn)' }}>
              {h.ready ? <CircleCheck size={14} /> : <TriangleAlert size={14} />}
              <span>{present.length}/{h.files.length} files · {formatBytes(bytes)}</span>
            </div>
            {missing.length > 0 && (
              <p className="mt-1 break-words font-mono text-[10.5px] text-[var(--fg-faint)]">
                Not on disk: {missing.map((f) => f.file).join(', ')}. {h.ready ? 'These are optional.' : 'They must be installed and verified before use; startup and rendering do not fetch them.'}
              </p>
            )}
          </Panel>
        );
      })}
    </div>
  );
}
