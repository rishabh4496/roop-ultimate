import React, { useEffect, useState } from 'react';
import { Check, Copy, Download, FolderOpen, Image as ImageIcon, Loader2, RefreshCw, Tag, Trash2, Users, X } from 'lucide-react';
import { useFacesetMembers } from './useFacesetMembers';
import { copyText, reveal } from './outputActions';
import { ago, bytes, when } from './format';

// The faceset detail drawer: the saved faces (read from the .fsz itself) with their quality scores, the
// file's facts, rename, tags and the actions. Members and scores come from the archive's own
// metadata.json, so a legacy faceset (PNG-only) shows its faces without scores.

const tone = (s) => (s >= 0.75 ? 'var(--ok)' : s >= 0.55 ? 'var(--accent-2)' : s >= 0.4 ? 'var(--warn)' : 'var(--danger)');

function Members({ entry }) {
  const st = useFacesetMembers(entry);
  if (st.loading) return <div className="flex items-center gap-2 py-4 text-[12px] text-[var(--fg-dim)]" aria-busy="true"><Loader2 size={14} className="animate-spin" /> Reading the saved faces…</div>;
  if (st.error) return <div className="py-3 text-[12px] text-[var(--warn)]" role="alert" data-testid="faceset-members-error">Could not read this faceset's faces: {st.error}</div>;
  const { members, summary } = st.data;
  if (!members.length) return <div className="py-3 text-[12px] text-[var(--fg-faint)]">This archive holds no face images.</div>;
  return (
    <div data-testid="faceset-members">
      <div className="mb-2 flex flex-wrap gap-1.5 text-[11px]">
        <span className="chip"><b>{summary.total}</b> saved face{summary.total === 1 ? '' : 's'}</span>
        {summary.average != null && <span className="chip" title="Mean quality score of the saved faces (0–1)">avg quality <b style={{ color: tone(summary.average) }}>{summary.average.toFixed(2)}</b></span>}
        {summary.rejected ? <span className="chip" title="Candidates the builder dropped (blur, duplicate, outlier)"><b>{summary.rejected}</b> rejected at build</span> : null}
        {!summary.v2 && <span className="chip" title="Saved before FaceSet V2: no quality data in the file">legacy format</span>}
      </div>
      {summary.sourceName && <div className="mb-2 truncate font-mono text-[10.5px] text-[var(--fg-faint)]" title={summary.sourceName}>built from {summary.sourceName}</div>}
      <ul className="grid grid-cols-3 gap-2">
        {members.map((m) => (
          <li key={m.name} className="overflow-hidden rounded-lg border border-[var(--rule)] bg-black">
            <img src={m.url} alt={`Saved face ${m.name}`} className="aspect-square w-full object-cover" />
            <div className="px-1.5 py-1 font-mono text-[10px] leading-tight">
              {m.score != null ? (
                <>
                  <div className="flex justify-between"><span className="text-[var(--fg-faint)]">quality</span><span style={{ color: tone(m.score) }}>{m.score.toFixed(2)}</span></div>
                  <div className="bar mt-0.5 !h-1"><i style={{ width: `${Math.round(m.score * 100)}%`, background: tone(m.score), boxShadow: 'none' }} /></div>
                </>
              ) : <span className="text-[var(--fg-faint)]">no score</span>}
              {m.yaw != null && <div className="mt-0.5 text-[var(--fg-faint)]" title="Head yaw / pitch in degrees">yaw {Math.round(m.yaw)}° · pitch {m.pitch != null ? Math.round(m.pitch) : '–'}°</div>}
            </div>
          </li>
        ))}
      </ul>
      {summary.total > members.length && <div className="mt-1.5 text-[11px] text-[var(--fg-faint)]">Showing the first {members.length} of {summary.total}.</div>}
    </div>
  );
}

export default function FacesetDrawer({ entry, tags, onClose, onLoad, onRename, onDelete, onRebuild }) {
  const [name, setName] = useState(entry.name);
  const [tag, setTag] = useState('');
  useEffect(() => { setName(entry.name); setTag(''); }, [entry.filename, entry.name]);
  const mine = tags.of(entry.filename);
  return (
    <div className="sa-drawer rounded-xl border border-[var(--rule)] bg-black/30 p-3" data-testid="library-drawer">
      <div className="flex items-start gap-2">
        {entry.thumb ? <img src={entry.thumb} alt="" className="h-14 w-14 shrink-0 rounded-lg object-cover" /> : <span className="grid h-14 w-14 shrink-0 place-items-center rounded-lg bg-black"><Users size={20} className="text-[var(--fg-faint)]" /></span>}
        <div className="min-w-0 flex-1">
          <div className="break-all text-[14px] font-semibold text-white">{entry.name}</div>
          <div className="font-mono text-[10.5px] text-[var(--fg-faint)]">{entry.faces ?? '?'} face{entry.faces === 1 ? '' : 's'} · {bytes(entry.size)} · {ago(entry.mtime)}</div>
        </div>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Close the faceset details" onClick={onClose}><X size={14} /></button>
      </div>

      <div className="mt-3 grid grid-cols-2 gap-1.5">
        <button type="button" className="btn btn-primary btn-sm col-span-2" onClick={() => onLoad(entry)} data-testid="library-drawer-load"><Download size={13} /> Load into the cast</button>
        <button type="button" className="btn btn-sm" onClick={() => reveal(entry.path)}><FolderOpen size={13} /> Show in folder</button>
        <button type="button" className="btn btn-sm" onClick={() => onRebuild(entry)} title="Re-pick the most frontal face as the thumbnail"><RefreshCw size={13} /> Rebuild thumb</button>
        <button type="button" className="btn btn-danger btn-sm col-span-2" onClick={() => onDelete([entry])}><Trash2 size={13} /> Delete from the library</button>
      </div>

      <form className="mt-3" onSubmit={(e) => { e.preventDefault(); if (name.trim() && name.trim() !== entry.name) onRename(entry, name.trim()); }}>
        <label className="field-label" htmlFor="fs-rename">Name</label>
        <div className="flex gap-1.5">
          <input id="fs-rename" className="input !h-8 text-[12.5px]" value={name} onChange={(e) => setName(e.target.value)} />
          <button type="submit" className="btn btn-sm btn-icon" aria-label="Save the name" disabled={!name.trim() || name.trim() === entry.name}><Check size={13} /></button>
        </div>
      </form>

      <section className="mt-3" aria-label="Tags">
        <div className="field-label">Tags <span className="text-[var(--fg-faint)]">(kept in this browser)</span></div>
        <div className="flex flex-wrap gap-1.5">
          {mine.map((t) => (
            <span key={t} className="chip !pr-1">{t}<button type="button" className="btn btn-ghost btn-icon !h-5 !w-5 !rounded-md" aria-label={`Remove the tag ${t}`} onClick={() => tags.remove(entry.filename, t)}><X size={10} /></button></span>
          ))}
          {!mine.length && <span className="text-[11.5px] text-[var(--fg-faint)]">No tags yet.</span>}
        </div>
        <form className="mt-1.5 flex gap-1.5" onSubmit={(e) => { e.preventDefault(); tags.add([entry.filename], tag); setTag(''); }}>
          <input className="input !h-8 text-[12px]" list="sa-tag-list" placeholder="Add a tag" aria-label="Add a tag" value={tag} onChange={(e) => setTag(e.target.value)} maxLength={24} />
          <button type="submit" className="btn btn-sm" disabled={!tag.trim()}><Tag size={12} /> Add</button>
        </form>
      </section>

      <section className="mt-3" aria-label="Saved faces">
        <div className="field-label"><ImageIcon size={12} className="mr-1 inline" />Saved faces</div>
        <Members entry={entry} />
      </section>

      <div className="mt-3 flex items-start gap-1.5 text-[10.5px] text-[var(--fg-faint)]">
        <span className="selectable min-w-0 flex-1 break-all font-mono">{entry.path}</span>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Copy the path" title="Copy the path" onClick={() => copyText(entry.path, 'Path copied')}><Copy size={12} /></button>
      </div>
      <div className="mt-1 text-[10.5px] text-[var(--fg-faint)]" title={when(entry.mtime)}>Saved {when(entry.mtime)}</div>
    </div>
  );
}

