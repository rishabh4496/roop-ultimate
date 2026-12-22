import React from 'react';
import { Clock, Film, FolderOpen, ListPlus, RotateCcw, Star, Trash2 } from 'lucide-react';
import { dur, when } from './format';
import { facesPerSec, runName, runStatus, timeOf } from './historyModel';
import RunTelemetry from './RunTelemetry';

// One run in the History list. Wide, the numbers line up under the sortable column heads; narrow, each
// number becomes a labelled chip under the name (CSS in screens-a.css). The checkbox picks it for the
// compare drawer; the star pins it (kept in roop.v2.sa.history.pins).

const KEY_SETTINGS = ['selected_enhancer', 'mask_engine', 'detector_engine', 'face_detection_mode', 'subsample_upscale'];
const STATUS_TEXT = { verified: 'Verified', problems: 'Problems', unverified: '' };

export default function HistoryRow({ e, picked, pinned, hot, existing, outputPath, presets, onPick, onPin, onApply, onRerender, onDelete, onReveal, onExport }) {
  const first = (e.outputs || [])[0];
  const kind = first ? existing.get(first) : null;
  const status = runStatus(e);
  const fpf = facesPerSec(e);
  return (
    <li id={`run-${e.id}`} className={`tile sa-hrow ${picked ? 'selected' : ''} ${hot ? 'sa-hot' : ''}`} data-testid="history-run">
      <label className="sa-hrow-pick" title="Compare">
        <input type="checkbox" className="h-4 w-4 accent-[var(--accent)]" checked={picked} onChange={() => onPick(e.id)} aria-label="Compare this run" />
      </label>
      <button type="button" className={`btn btn-ghost btn-sm btn-icon sa-hrow-pin ${pinned ? 'on' : ''}`} aria-pressed={pinned} aria-label={pinned ? 'Unpin this run' : 'Pin this run'} title={pinned ? 'Unpin' : 'Pin to keep it handy'} onClick={() => onPin(e.id)}>
        <Star size={14} fill={pinned ? 'currentColor' : 'none'} />
      </button>
      <div className="sa-hrow-main">
        <div className="flex min-w-0 items-center gap-2">
          {kind === 'image' ? <img src={`/outputs/${encodeURIComponent(first)}`} alt="" loading="lazy" className="sa-hthumb" /> : <span className="sa-hthumb grid place-items-center"><Film size={14} className="text-[var(--fg-faint)]" /></span>}
          <div className="min-w-0">
            <div className="truncate text-[13.5px] font-semibold text-white" title={runName(e)}>{runName(e)}</div>
            <div className="flex flex-wrap items-center gap-x-2 font-mono text-[10.5px] text-[var(--fg-faint)]">
              <span><Clock size={10} className="mr-1 inline" />{when(timeOf(e))}</span>
              {STATUS_TEXT[status] && <span style={{ color: status === 'problems' ? 'var(--danger)' : 'var(--ok)' }} title="From the run's stage report">{STATUS_TEXT[status]}</span>}
            </div>
          </div>
        </div>
        <div className="mt-1.5 flex flex-wrap gap-1.5">
          {KEY_SETTINGS.filter((k) => e.settings?.[k] != null).map((k) => <span key={k} className="chip" title={k}>{String(e.settings[k])}</span>)}
        </div>
        <RunTelemetry telemetry={e.report?.telemetry} className="mt-1.5" />
        {(e.outputs || []).length > 0 && (
          <div className="mt-2 flex flex-wrap items-center gap-1.5">
            {e.outputs.map((name) => (
              <span key={name} className="flex min-w-0 max-w-full items-center gap-1 rounded-lg border border-[var(--rule)] bg-black/40 py-0.5 pl-2 pr-0.5 font-mono text-[11px]">
                <a className="min-w-0 max-w-[260px] truncate text-[var(--accent-2)] hover:underline" href={`/outputs/${encodeURIComponent(name)}`} target="_blank" rel="noreferrer">{name}</a>
                {outputPath && <button type="button" className="btn btn-ghost btn-sm btn-icon !h-6 !w-6 shrink-0" aria-label={`Reveal ${name}`} title="Show in folder" onClick={() => onReveal(name)}><FolderOpen size={12} /></button>}
                {presets.length > 0 && (
                  <select className="select !h-6 !py-0 !pl-1.5 !pr-6 text-[11px]" style={{ width: 'auto' }} value="" aria-label={`Export ${name}`} onChange={(ev) => { if (ev.target.value) onExport(name, ev.target.value); }}>
                    <option value="">export…</option>
                    {presets.map((p) => <option key={p.key || p.id || p.name} value={p.key || p.id || p.name}>{p.label || p.name || p.key}</option>)}
                  </select>
                )}
              </span>
            ))}
          </div>
        )}
      </div>
      <span className="sa-hcell sa-hmodel" data-label="model" title="swap_model">{e.settings?.swap_model != null ? String(e.settings.swap_model) : '—'}</span>
      <span className="sa-hcell" data-label="frames">{e.frames ?? '—'}</span>
      <span className="sa-hcell" data-label="fps">{e.fps ? Number(e.fps).toFixed(1) : '—'}</span>
      <span className="sa-hcell" data-label="time">{e.duration_s ? dur(e.duration_s) : '—'}</span>
      <span className="sa-hcell" data-label="faces/s">{fpf != null ? fpf.toFixed(2) : '—'}</span>
      <div className="sa-hrow-acts">
        {e.settings && <button type="button" className="btn btn-sm" onClick={() => onApply(e)} title="Use these settings again"><RotateCcw size={13} /> Apply settings</button>}
        {e.settings && <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Queue a re-render with these settings" title="Queue a render of the Studio's current target and source with these settings" onClick={() => onRerender(e)} data-testid="history-rerender"><ListPlus size={14} /></button>}
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Delete from history" title="Delete from history" onClick={() => onDelete(e)}><Trash2 size={14} /></button>
      </div>
    </li>
  );
}
