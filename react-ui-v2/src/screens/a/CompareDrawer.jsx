import React, { useMemo, useState } from 'react';
import { ArrowLeftRight, RotateCcw, X } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { Panel } from '../../fx/effects';
import { notify } from '../../ui/controls';
import { dur, when } from './format';
import { delta, diffSettings, facesPerSec, METRICS, runName, runSettings, runStatus, show, timeOf } from './historyModel';

// The History compare drawer: two runs (or one run against the settings the Studio has now), their
// numbers side by side, and every setting that differs. Click a value to put it into the Studio's
// settings; "Apply" takes a whole run's settings (the same call as the row's Apply settings).

const METRIC_ROWS = [
  ['Frames', (e) => e.frames, (v) => String(v), null],
  ['Speed', (e) => METRICS.fps(e), (v) => `${v.toFixed(1)} fps`, 'up'],
  ['Render time', (e) => METRICS.duration(e), (v) => dur(v), 'down'],
  ['Faces / s', (e) => facesPerSec(e), (v) => v.toFixed(2), 'up'],
  ['Report', (e) => runStatus(e), (v) => v, null],
];

function Delta({ a, b, better }) {
  const d = delta(typeof a === 'number' ? a : null, typeof b === 'number' ? b : null);
  if (d == null || Math.abs(d) < 0.05) return <span className="text-[var(--fg-faint)]">—</span>;
  const good = better === 'up' ? d > 0 : better === 'down' ? d < 0 : null;
  return <span className="font-mono" style={{ color: good == null ? 'var(--fg-dim)' : good ? 'var(--ok)' : 'var(--danger)' }}>{d > 0 ? '+' : ''}{d.toFixed(1)}%</span>;
}

const apply = (settings) => { useStudio.getState().setSettings(settings || {}); notify('Settings applied'); };

export default function CompareDrawer({ a, b, onClear, onSwap }) {
  const current = useStudio((s) => s.settings);
  const [q, setQ] = useState('');
  const aSettings = useMemo(() => runSettings(a.settings), [a.settings]);
  const bSettings = useMemo(() => runSettings(b ? b.settings : current), [b, current]);
  const keys = useMemo(() => diffSettings(aSettings, bSettings), [aSettings, bSettings]);
  const shown = keys.filter((k) => !q || k.toLowerCase().includes(q.toLowerCase()));
  const nameB = b ? when(timeOf(b)) : 'Current settings';
  return (
    <Panel title="Compare" accent={`${keys.length} setting${keys.length === 1 ? '' : 's'} differ`} beam data-testid="history-compare" className="sa-drawer"
      actions={<>
        {b && <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Swap A and B" title="Swap A and B" onClick={onSwap}><ArrowLeftRight size={14} /></button>}
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Close the comparison" title="Close" onClick={onClear}><X size={14} /></button>
      </>}>
      <div className="grid grid-cols-2 gap-2 text-[11.5px]">
        <div className="rounded-lg border border-[var(--rule)] bg-black/30 p-2">
          <div className="font-mono text-[10px] text-[var(--accent)]">A</div>
          <div className="truncate font-semibold text-white" title={runName(a)}>{runName(a)}</div>
          <div className="text-[var(--fg-faint)]">{when(timeOf(a))}</div>
          {Object.keys(aSettings).length > 0 && <button type="button" className="btn btn-sm mt-1.5" onClick={() => apply(aSettings)}><RotateCcw size={12} /> Apply A</button>}
        </div>
        <div className="rounded-lg border border-[var(--rule)] bg-black/30 p-2">
          <div className="font-mono text-[10px] text-[var(--accent-2)]">B</div>
          <div className="truncate font-semibold text-white">{b ? runName(b) : 'Studio settings'}</div>
          <div className="text-[var(--fg-faint)]">{nameB}</div>
          {b && Object.keys(bSettings).length > 0 && <button type="button" className="btn btn-sm mt-1.5" onClick={() => apply(bSettings)}><RotateCcw size={12} /> Apply B</button>}
        </div>
      </div>
      {!b && <p className="mt-2 text-[11.5px] text-[var(--fg-faint)]">Tick a second run to compare two runs; until then A is compared with the settings the Studio has now.</p>}

      {b && (
        <table className="mt-3 w-full text-left text-[11.5px]" data-testid="history-compare-metrics">
          <thead><tr className="text-[var(--fg-faint)]"><th className="py-1 pr-2 font-medium">Metric</th><th className="py-1 pr-2 font-medium">A</th><th className="py-1 pr-2 font-medium">B</th><th className="py-1 font-medium">B vs A</th></tr></thead>
          <tbody>
            {METRIC_ROWS.map(([label, get, fmt, better]) => {
              const va = get(a); const vb = get(b);
              return (
                <tr key={label} className="border-t border-[var(--rule)]">
                  <td className="py-1 pr-2 text-[var(--fg-dim)]">{label}</td>
                  <td className="py-1 pr-2 font-mono">{va == null ? '—' : fmt(va)}</td>
                  <td className="py-1 pr-2 font-mono">{vb == null ? '—' : fmt(vb)}</td>
                  <td className="py-1"><Delta a={va} b={vb} better={better} /></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}

      <div className="mt-3 flex items-center gap-2">
        <label className="min-w-0 flex-1">
          <span className="sr-only">Filter the settings</span>
          <input type="search" className="input !h-8 text-[12px]" placeholder="Filter settings" value={q} onChange={(e) => setQ(e.target.value)} />
        </label>
      </div>
      {keys.length === 0 ? (
        <div className="mt-2 text-[12.5px] text-[var(--fg-dim)]">Identical settings.</div>
      ) : (
        <div className="sa-scroll mt-2 max-h-[46vh] overflow-y-auto">
          <table className="w-full text-left font-mono text-[11.5px]" data-testid="history-compare-diff">
            <thead><tr className="text-[var(--fg-faint)]"><th className="py-1 pr-3 font-medium">setting</th><th className="py-1 pr-3 font-medium text-[var(--accent)]">A</th><th className="py-1 font-medium text-[var(--accent-2)]">B</th></tr></thead>
            <tbody>
              {shown.map((k) => (
                <tr key={k} className="border-t border-[var(--rule)]">
                  <td className="py-1 pr-3 align-top text-[var(--fg-dim)]">{k}</td>
                  {[aSettings[k], bSettings[k]].map((v, i) => (
                    <td key={i} className={`max-w-[180px] py-1 align-top ${i === 0 ? 'pr-3' : ''}`}>
                      {v === undefined
                        ? <span className="text-[var(--fg-faint)]">—</span>
                        : <button type="button" className="sa-val truncate" style={{ color: i === 0 ? 'var(--accent)' : 'var(--accent-2)' }} title={`${show(v)} — click to use this value in the Studio`}
                          onClick={() => { useStudio.getState().setSetting(k, v); notify(`${k} set to ${show(v)}`); }}>{show(v)}</button>}
                    </td>
                  ))}
                </tr>
              ))}
              {!shown.length && <tr><td colSpan={3} className="py-3 text-center text-[var(--fg-faint)]">No setting matches “{q}”.</td></tr>}
            </tbody>
          </table>
        </div>
      )}
    </Panel>
  );
}
