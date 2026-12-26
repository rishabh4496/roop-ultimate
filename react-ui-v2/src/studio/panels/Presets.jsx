import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Check, Download, Pencil, Trash2, Upload, X, RotateCcw, ArrowLeftRight, Save, Cpu } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { usePresets } from '../../engine/presetStore';
import {
  PIPELINE_KEYS, LOOK_KEYS, builtinPresets, diffPatch, fitToMeta, isPresetKey, matchesPatch, pick, slotDistance, SLOT_IDS, cleanName,
} from '../../engine/presets';
import { downloadText } from '../../engine/interchange';
import { confirmFirst } from '../../engine/ask';
import { notify } from '../../ui/controls';

// ── The diff shown before anything is applied ────────────────────────────────
// `spec`: { title, patch, notes: [string], warn: string|null }. Rows are only the keys that would change.
export function DiffDialog({ spec, onApply, onCancel }) {
  const settings = useStudio((s) => s.settings);
  const rows = useMemo(() => diffPatch(settings, spec.patch), [settings, spec.patch]);
  const apply = useRef(null);
  useEffect(() => { apply.current?.focus(); }, []);
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') { e.stopPropagation(); onCancel(); } };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  }, [onCancel]);
  return createPortal(
    <div className="st-modal-back" onMouseDown={(e) => { if (e.target === e.currentTarget) onCancel(); }}>
      <div className="st-modal" role="dialog" aria-modal="true" aria-label={`Apply ${spec.title}`} data-testid="preset-diff">
        <h3 className="st-modal-title">{spec.title}</h3>
        {spec.warn && <div className="st-note st-note-warn"><Cpu size={13} aria-hidden="true" /> {spec.warn}</div>}
        {rows.length ? (
          <table className="st-diff">
            <caption className="sr-only">Settings that change</caption>
            <thead><tr><th scope="col">Setting</th><th scope="col">Now</th><th scope="col">After</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.key} data-testid="preset-diff-row">
                  <th scope="row">{r.label}</th><td>{r.fromText}</td><td className="st-diff-to">{r.toText}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <p className="st-note">Everything in this preset is already set.</p>}
        {spec.notes.map((n) => <p key={n} className="st-note">{n}</p>)}
        <p className="st-note">Ctrl+Z undoes it in one step.</p>
        <div className="st-modal-actions">
          <button type="button" className="btn btn-ghost" onClick={onCancel}>Cancel</button>
          <button ref={apply} type="button" className="btn btn-primary" disabled={!rows.length} onClick={() => onApply(spec)} data-testid="preset-diff-apply"><Check size={14} /> Apply {rows.length || ''} change{rows.length === 1 ? '' : 's'}</button>
        </div>
      </div>
    </div>,
    document.body,
  );
}

/** What applying a stored preset (a user's or a profile from 1.0) would do, as a DiffDialog spec. */
export function specForSettings(title, stored, meta) {
  const onlyKnown = pick(stored);
  const { patch, dropped } = fitToMeta(onlyKnown, meta);
  const ignored = Object.keys(stored || {}).filter((k) => !isPresetKey(k)).length;
  const notes = [];
  if (ignored) notes.push(`${ignored} other setting${ignored === 1 ? '' : 's'} saved in this preset ${ignored === 1 ? 'is' : 'are'} not pipeline or look settings and stay${ignored === 1 ? 's' : ''} as they are.`);
  if (dropped.length) notes.push(`Skipped: ${dropped.map((d) => `${d.key} (${d.why})`).join(', ')}.`);
  return { title, patch, notes, warn: null };
}

const stamp = (ts) => (ts ? new Date(ts).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' }) : '');

// ── Presets drawer ───────────────────────────────────────────────────────────
export function PresetsDrawer({ onRequest, chosenPreset = '' }) {
  const meta = useStudio((s) => s.meta);
  const settings = useStudio((s) => s.settings);
  const defaults = useStudio((s) => s.settingsDefaults);
  const list = usePresets((s) => s.list);
  const synced = usePresets((s) => s.synced);
  const [name, setName] = useState('');
  const [renaming, setRenaming] = useState(null);
  const [draft, setDraft] = useState('');
  const file = useRef(null);
  useEffect(() => { usePresets.getState().load(); useStudio.getState().loadDefaults(); }, []);
  const builtins = useMemo(() => builtinPresets(meta), [meta]);
  const primary = builtins.filter((p) => !p.secondary);
  const secondary = builtins.filter((p) => p.secondary);
  const chosen = builtins.find((p) => p.id === chosenPreset);
  const drift = chosen ? diffPatch(settings, chosen.patch) : [];
  const sub7 = !!meta?.is_sub_7gb_gpu;
  const exists = list.some((p) => p.name === cleanName(name));
  const requestBuiltin = (p) => onRequest({
    title: `${p.name} preset`, patch: p.patch,
    notes: p.dropped.length ? [`Skipped, this engine does not offer: ${p.dropped.map((d) => d.key).join(', ')}.`] : [],
    warn: p.heavy && sub7 ? 'This GPU reports under 7 GB of VRAM; this preset wants 8 GB or more and may run out of memory.' : null,
    presetId: p.id,
  });

  const save = (e) => {
    e.preventDefault();
    const saved = usePresets.getState().save(name, settings);
    if (!saved) return;
    notify(`${exists ? 'Replaced' : 'Saved'} preset “${saved}”`);
    setName('');
  };
  const doImport = async (e) => {
    const f = e.target.files?.[0];
    e.target.value = '';
    if (!f) return;
    try { notify(`Imported ${usePresets.getState().importText(await f.text())} preset(s)`); } catch (err) { notify(err.message, 'error'); }
  };
  const resetToDefaults = () => {
    const patch = pick(defaults || {}, [...PIPELINE_KEYS, ...LOOK_KEYS]);
    onRequest({ title: 'Reset pipeline and look to the defaults', patch, notes: [], warn: null });
  };

  return (
    <div className="st-drawer" data-testid="presets-drawer">
      <h3 className="st-drawer-title">Quality presets</h3>
      <div className="st-presets" role="group" aria-label="Quality presets">
        {primary.map((p) => {
          const active = matchesPatch(settings, p.patch);
          const heavy = p.heavy && sub7;
          const dirty = p.id === chosenPreset && drift.length > 0;
          return (
            <button key={p.id} type="button" className="st-preset" aria-pressed={active} title={p.hint} data-testid={`preset-builtin-${p.id}`} data-dirty={dirty ? 'true' : undefined}
              onClick={() => requestBuiltin(p)}>
              <b>{p.name}{p.recommended && <em className="badge badge-ok">default</em>}{dirty && <em className="badge badge-warn">modified</em>}</b>
              <span>{p.hint}</span>
              {p.recommended && sub7 && <em className="badge badge-ok">suits this GPU</em>}
              {heavy && <em className="badge badge-warn">8 GB+</em>}
            </button>
          );
        })}
        {!builtins.length && <p className="st-note">The engine has not told us its models yet.</p>}
      </div>
      {secondary.length > 0 && <div className="mt-2 flex flex-wrap items-center gap-1.5" role="group" aria-label="Other profiles">
        <span className="field-hint">Other profiles</span>
        {secondary.map((p) => <button key={p.id} type="button" className="chip" aria-pressed={matchesPatch(settings, p.patch)} title={p.hint}
          data-testid={`preset-builtin-${p.id}`} onClick={() => requestBuiltin(p)}>{p.name}</button>)}
      </div>}
      {chosen && drift.length > 0 && <div className="st-note st-note-warn mt-2 flex items-center gap-2" role="status" data-testid="preset-builtin-dirty">
        <span className="min-w-0 flex-1" title={drift.map((row) => row.label).join(', ')}>
          {drift.length} setting{drift.length === 1 ? '' : 's'} changed from {chosen.name}: {drift.slice(0, 3).map((row) => row.label).join(', ')}{drift.length > 3 ? '…' : ''}
        </span>
        <button type="button" className="btn btn-sm" onClick={() => requestBuiltin(chosen)} data-testid="preset-builtin-reset">
          <RotateCcw size={12} aria-hidden="true" /> Reset to preset
        </button>
      </div>}

      <h3 className="st-drawer-title">Your presets{synced === false ? <small title="The engine could not store the list; it is kept in this browser"> · this browser only</small> : null}</h3>
      <ul className="st-userlist">
        {list.map((p) => (
          <li key={p.name} className="st-userrow" data-testid="preset-user">
            {renaming === p.name ? (
              <form className="flex min-w-0 flex-1 items-center gap-1" onSubmit={(e) => { e.preventDefault(); const n = usePresets.getState().rename(p.name, draft); setRenaming(null); if (n) notify(`Renamed to “${n}”`); }}>
                <label className="sr-only" htmlFor={`rn-${p.name}`}>New name for {p.name}</label>
                <input id={`rn-${p.name}`} className="input !h-7 min-w-0 flex-1 text-[12px]" autoFocus maxLength={40} value={draft} onChange={(e) => setDraft(e.target.value)} onKeyDown={(e) => { if (e.key === 'Escape') setRenaming(null); }} />
                <button type="submit" className="btn btn-sm btn-icon" aria-label="Save name"><Check size={13} /></button>
                <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Cancel rename" onClick={() => setRenaming(null)}><X size={13} /></button>
              </form>
            ) : (<>
              <button type="button" className="st-userapply" title={`Apply “${p.name}”${p.ts ? ` (saved ${stamp(p.ts)})` : ''}`} aria-pressed={matchesPatch(settings, pick(p.settings))}
                onClick={() => onRequest(specForSettings(`Preset “${p.name}”`, p.settings, meta))}>{p.name}</button>
              <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label={`Rename preset ${p.name}`} title="Rename" onClick={() => { setDraft(p.name); setRenaming(p.name); }}><Pencil size={12} /></button>
              <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label={`Delete preset ${p.name}`} title="Delete"
                onClick={async () => { if (await confirmFirst({ title: `Delete the preset “${p.name}”?`, verb: 'Delete' })) usePresets.getState().remove(p.name); }}><Trash2 size={12} /></button>
            </>)}
          </li>
        ))}
        {!list.length && <li className="st-note">None yet. Set the pipeline and look the way you like, name it below.</li>}
      </ul>
      <form className="mt-2 flex gap-1.5" onSubmit={save}>
        <label className="sr-only" htmlFor="preset-name">Preset name</label>
        <input id="preset-name" className="input !h-8 min-w-0 flex-1 text-[12px]" placeholder="Name the current setup" maxLength={40} value={name} onChange={(e) => setName(e.target.value)} data-testid="preset-save-name" />
        <button type="submit" className="btn btn-sm" disabled={!cleanName(name)} title={exists ? 'A preset with this name exists: it is replaced' : 'Save the current pipeline and look'} data-testid="preset-save"><Save size={13} /> {exists ? 'Replace' : 'Save'}</button>
      </form>
      <div className="mt-2 flex flex-wrap gap-1.5">
        <button type="button" className="btn btn-ghost btn-sm" disabled={!list.length} onClick={() => downloadText(usePresets.getState().exportText(), 'roop_presets.json', 'application/json')} data-testid="preset-export"><Download size={13} /> Export</button>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => file.current?.click()} data-testid="preset-import"><Upload size={13} /> Import</button>
        <input ref={file} type="file" accept="application/json,.json" className="hidden" onChange={doImport} aria-label="Preset file" />
        <button type="button" className="btn btn-ghost btn-sm ml-auto" disabled={!defaults} onClick={resetToDefaults} title="Put the pipeline and look back to what a fresh install uses"><RotateCcw size={13} /> Defaults</button>
      </div>
    </div>
  );
}

// ── A / B setups ─────────────────────────────────────────────────────────────
export function SetupsDrawer() {
  const settings = useStudio((s) => s.settings);
  const slots = useStudio((s) => s.slots);
  const active = useStudio((s) => s.activeSlot);
  const { storeSlot, recallSlot, swapSlots } = useStudio.getState();
  const other = active === 'A' ? 'B' : 'A';
  return (
    <div className="st-drawer" data-testid="setups-drawer">
      <h3 className="st-drawer-title">Setups A / B</h3>
      <p className="st-note">Keep two versions of the pipeline and look and flip between them to judge a change on the same frame.</p>
      <div className="st-slots">
        {SLOT_IDS.map((id) => {
          const slot = slots[id];
          const rows = slot ? diffPatch(settings, slot.settings) : [];
          return (
            <div key={id} className="st-slot" data-active={active === id ? 'true' : undefined} data-testid={`slot-${id}`}>
              <div className="flex items-center gap-1.5">
                <b className="st-slot-id">{id}</b>
                <span className="min-w-0 flex-1 truncate text-[11px] text-[var(--fg-dim)]">
                  {!slot ? 'empty' : active === id ? (rows.length ? `${rows.length} edit${rows.length === 1 ? '' : 's'} since stored` : 'in use') : `${slotDistance(settings, slot)} differ from now`}
                </span>
              </div>
              <div className="mt-1.5 flex flex-wrap gap-1">
                <button type="button" className="btn btn-sm" onClick={() => { storeSlot(id); notify(`Stored the current setup as ${id}`); }} data-testid={`slot-store-${id}`} title={`Keep the current pipeline and look as setup ${id}`}><Save size={12} /> Store</button>
                <button type="button" className="btn btn-sm" disabled={!slot || (active === id && !rows.length)} onClick={() => { recallSlot(id); notify(`Setup ${id} applied. Ctrl+Z undoes it`, 'info'); }} data-testid={`slot-recall-${id}`}>Use {id}</button>
              </div>
              {slot && active !== id && rows.length > 0 && (
                <ul className="st-slotdiff">
                  {rows.slice(0, 5).map((r) => <li key={r.key}><span>{r.label}</span> <b>{r.toText}</b></li>)}
                  {rows.length > 5 && <li>+{rows.length - 5} more</li>}
                </ul>
              )}
            </div>
          );
        })}
      </div>
      <button type="button" className="btn btn-sm mt-2 w-full" disabled={!active || !slots[other]} onClick={() => { if (swapSlots()) notify(`Now on setup ${other}`, 'info'); }} data-testid="slot-swap"
        title={active ? `Keep what you changed in ${active}, then load ${other}` : 'Store a setup first'}><ArrowLeftRight size={13} /> Swap {active || 'A'} ⇄ {active ? other : 'B'}</button>
    </div>
  );
}
