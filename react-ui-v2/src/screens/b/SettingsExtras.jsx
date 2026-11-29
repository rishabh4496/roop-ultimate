import React from 'react';
import { RotateCcw, Undo2, FileUp, X, Check, AlertTriangle } from 'lucide-react';
import { Panel } from '../../fx/effects';
import { highlightParts, needsRestart, showValue } from './settingsModel';

// Pieces of the Settings screen that are not a setting's own control: match highlighting, the restart
// badge, the three-way diff table and the import preview.

export function Hi({ text, q }) {
  const parts = highlightParts(text, q);
  if (parts.length === 1 && !parts[0].hit) return <>{text}</>;
  return <>{parts.map((p, i) => (p.hit ? <mark key={i} className="sb-mark">{p.text}</mark> : <React.Fragment key={i}>{p.text}</React.Fragment>))}</>;
}

export const RestartBadge = () => (
  <span className="badge badge-warn !text-[10px]" title="This setting is read when the app starts (or when the inference sessions are built). Saving it is not enough: restart the app to apply it.">restart to apply</span>
);

/** Default / saved / staged for every setting that is staged or off its default. */
export function DiffTable({ rows, q, onToDefault, onRevert }) {
  if (!rows.length) {
    return <div className="py-10 text-center text-[13px] text-[var(--fg-dim)]" data-testid="settings-diff-empty">Nothing differs: every setting shown is at this machine's default and nothing is staged.</div>;
  }
  return (
    <div className="overflow-x-auto" data-testid="settings-diff">
      <table className="w-full min-w-[640px] border-collapse text-left text-[12px]">
        <thead>
          <tr className="font-mono text-[10px] uppercase tracking-[0.12em] text-[var(--fg-faint)]">
            <th className="py-1.5 pr-3 font-medium">Setting</th>
            <th className="pr-3 font-medium">Default</th>
            <th className="pr-3 font-medium">Saved</th>
            <th className="pr-3 font-medium">Current</th>
            <th className="w-[148px] font-medium"><span className="sr-only">Actions</span></th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ item, def, saved, current, staged, offDefault }) => (
            <tr key={item.key} className="border-t border-[var(--rule)] align-top" data-staged={staged || undefined}>
              <td className="py-2 pr-3">
                <div className="text-white"><Hi text={item.label} q={q} /></div>
                <div className="font-mono text-[10.5px] text-[var(--fg-faint)]">{item.section} · {item.key}{needsRestart(item) ? ' · restart' : ''}</div>
              </td>
              <td className="pr-3 font-mono text-[11.5px] text-[var(--fg-dim)]">{showValue(def)}</td>
              <td className="pr-3 font-mono text-[11.5px] text-[var(--fg-dim)]">{showValue(saved)}</td>
              <td className="pr-3 font-mono text-[11.5px]" style={{ color: staged ? 'var(--accent)' : 'var(--accent-2)' }}>
                {showValue(current)}{staged && <span className="ml-1.5 badge badge-accent !text-[10px]">unsaved</span>}
              </td>
              <td className="py-1.5">
                <div className="flex gap-1">
                  {staged && <button type="button" className="btn btn-ghost btn-sm" onClick={() => onRevert(item)} aria-label={`Revert ${item.label} to the saved value`}><Undo2 size={12} /> Saved</button>}
                  {offDefault && <button type="button" className="btn btn-ghost btn-sm" onClick={() => onToDefault(item)} aria-label={`Reset ${item.label} to default`}><RotateCcw size={12} /> Default</button>}
                </div>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** What an imported file would change, before anything is staged. */
export function ImportPreview({ result, filename, onApply, onCancel }) {
  const { error, changes = [], rejected = [], unknown = [], unchanged = 0, note } = result;
  return (
    <Panel title="Import settings" accent={filename} className="border-[color-mix(in_oklab,var(--accent-2)_40%,transparent)]" data-testid="settings-import" role="region" aria-label="Import preview"
      actions={<button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Close import preview" onClick={onCancel}><X size={14} /></button>}>
      {error ? (
        <div className="flex items-start gap-2 text-[12.5px] text-[var(--danger)]" role="alert"><AlertTriangle size={14} className="mt-0.5 shrink-0" /> {error}</div>
      ) : (
        <>
          <p className="text-[12.5px] text-[var(--fg-dim)]">
            <b className="text-white">{changes.length}</b> setting{changes.length === 1 ? '' : 's'} would change, {unchanged} already match
            {rejected.length > 0 && <>, <b className="text-[var(--warn)]">{rejected.length}</b> rejected</>}
            {unknown.length > 0 && <>, {unknown.length} not in this engine's schema (skipped)</>}.
            Applying stages them: nothing is saved until you press Save.
          </p>
          {note && <p className="mt-1 text-[11.5px] text-[var(--warn)]">{note}</p>}
          {changes.length > 0 && (
            <div className="mt-2 max-h-[260px] overflow-auto rounded-xl border border-[var(--rule)]">
              <table className="w-full border-collapse text-left text-[12px]">
                <tbody>
                  {changes.map(({ item, from, to }) => (
                    <tr key={item.key} className="border-t border-[var(--rule)] first:border-0">
                      <td className="px-2.5 py-1.5"><span className="text-white">{item.label}</span>{needsRestart(item) && <> <RestartBadge /></>}<div className="font-mono text-[10.5px] text-[var(--fg-faint)]">{item.section}</div></td>
                      <td className="px-2 font-mono text-[11.5px] text-[var(--fg-dim)]">{showValue(from)}</td>
                      <td className="px-1 text-[var(--fg-faint)]">→</td>
                      <td className="px-2 font-mono text-[11.5px] text-[var(--accent-2)]">{showValue(to)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          {rejected.length > 0 && (
            <ul className="mt-2 space-y-0.5 text-[11.5px] text-[var(--warn)]">
              {rejected.slice(0, 8).map((r) => <li key={r.key}><span className="font-mono">{r.key}</span>: {r.reason}</li>)}
              {rejected.length > 8 && <li>…and {rejected.length - 8} more</li>}
            </ul>
          )}
        </>
      )}
      <div className="mt-3 flex gap-2">
        {!error && <button type="button" className="btn btn-primary btn-sm" disabled={!changes.length} onClick={onApply} data-testid="settings-import-apply"><Check size={13} /> Stage {changes.length} change{changes.length === 1 ? '' : 's'}</button>}
        <button type="button" className="btn btn-sm" onClick={onCancel}><FileUp size={13} /> Cancel</button>
      </div>
    </Panel>
  );
}
