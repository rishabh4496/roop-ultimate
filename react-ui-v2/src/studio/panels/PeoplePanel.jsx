import React, { memo, useMemo, useRef, useState } from 'react';
import { useShallow } from 'zustand/react/shallow';
import { Trash2, ScanFace, Users, Eraser, ArrowRight, Crosshair, Check, X, Pencil, Loader2, ScanSearch, Combine, WifiOff, UserCheck, UserX, Shuffle, Library } from 'lucide-react';
import { useStudio } from '../../engine/studio';
import { useAway, useRun } from '../../engine/run';
import { sourceNameAt } from '../../engine/payload';
import { peopleOf, hueOf, mappedSource, isSelectedPerson, personOfPreviewId } from '../people';
import { notify } from '../../ui/controls';
import { Section, SettingSelect } from './ui';
import { confirmFirst, RESCAN } from '../../engine/ask';
import { SOURCE_MIME } from './CastPanel';
import { usePersonStats } from './personStats';

const pct = (v) => `${Math.round(v * 100)}%`;
const tone = (c) => (c >= 0.5 ? 'ok' : c >= 0.25 ? 'warn' : 'bad');

/** Merge tool of the selected person. Capturing more angles lives in the left column (AnglePanel). */
function PersonTools({ p, people }) {
  const act = useStudio.getState();
  if (people.length < 2) return null;
  return (
    <div className="flex w-full flex-wrap items-center gap-1.5 border-t border-[var(--rule)] pt-1.5" data-testid="person-tools">
      {people.length > 1 && (
        <>
          <label className="sr-only" htmlFor={`merge-${p.id}`}>Merge {p.name} into</label>
          <select id={`merge-${p.id}`} className="select !h-7 ml-auto w-auto text-[11.5px]" value="" data-testid="person-merge"
            onChange={async (e) => {
              const into = people.find((q) => String(q.id) === e.target.value);
              if (into && await confirmFirst({ title: `Merge ${p.name} into ${into.name}?`, facts: [`Every captured angle of ${p.name} becomes ${into.name}'s.`], verb: 'Merge' })) act.mergePerson(p, into);
            }}>
            <option value="">Merge into…</option>
            {people.filter((q) => q.id !== p.id).map((q) => <option key={q.id} value={String(q.id)}>{q.name}</option>)}
          </select>
        </>
      )}
    </div>
  );
}

const PersonRow = memo(function PersonRow({ p, people, view, mode, stat, inFrame, sources, sourcesInfo, selectedSource }) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const [drop, setDrop] = useState(false);
  const act = useStudio.getState();
  const sel = isSelectedPerson(view, p);
  const src = mappedSource(view, p.id, sourcesInfo);
  const value = src == null ? 'auto' : String(src);
  const info = view.targetFacesInfo?.[p.faceIndex];
  const nameOf = (i) => sourceNameAt({ sources, sourcesInfo }, i);
  const accepts = (e) => e.dataTransfer?.types?.includes(SOURCE_MIME);
  return (
    <div className={`tile group st-person flex flex-wrap items-center gap-2 p-2 ${sel ? 'selected' : ''} ${drop ? 'st-drop' : ''}`} style={sel ? { borderColor: hueOf(p.rank) } : undefined}
      data-testid="person" data-person-id={String(p.id)}
      onDragOver={(e) => { if (accepts(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; setDrop(true); } }} onDragLeave={() => setDrop(false)}
      onDrop={(e) => {
        if (!accepts(e)) return;
        e.preventDefault(); setDrop(false);
        const i = Number(e.dataTransfer.getData(SOURCE_MIME));
        if (Number.isInteger(i) && i >= 0 && i < sources.length) { act.mapPerson(p.id, i); notify(`${p.name} becomes ${nameOf(i)}`, 'info'); }
      }}>
      {editing ? (
        <form className="flex min-w-0 flex-1 items-center gap-1.5" onSubmit={async (e) => { e.preventDefault(); if (await act.renamePerson(p, draft)) setEditing(false); }}>
          <label className="sr-only" htmlFor={`name-${p.id}`}>Name for {p.name}</label>
          <input id={`name-${p.id}`} className="input !h-8 min-w-0 flex-1 text-[12px]" autoFocus maxLength={40} value={draft} placeholder={`Person ${p.rank + 1}`}
            onChange={(e) => setDraft(e.target.value)} onKeyDown={(e) => { if (e.key === 'Escape') setEditing(false); }} data-testid="person-name-input" />
          <button type="submit" className="btn btn-sm btn-icon" aria-label="Save name"><Check size={14} /></button>
          <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Cancel" onClick={() => setEditing(false)}><X size={14} /></button>
        </form>
      ) : (<>
        <button type="button" data-person-nav onClick={() => act.selectPerson(p.id, p.faceIndex)} aria-pressed={sel} className="flex min-w-0 items-center gap-2 text-left">
          <span className="relative h-10 w-10 shrink-0 overflow-hidden rounded-full border-2" style={{ borderColor: hueOf(p.rank) }}>
            {p.thumb ? <img src={p.thumb} alt="" className="h-full w-full object-cover" /> : <ScanFace size={18} className="m-auto mt-2" />}
            {p.faceIndices?.length > 1 && <span className="absolute bottom-0 right-0 rounded bg-black/80 px-0.5 font-mono text-[8.5px] text-white" title={`${p.faceIndices.length} captured angles`}>{p.faceIndices.length}</span>}
          </span>
          <span className="min-w-0">
            <span className="block truncate text-[12.5px] font-semibold text-white" data-testid="person-name">{p.name}</span>
            <span className="block font-mono text-[10px]" style={{ color: `color-mix(in oklab, ${hueOf(p.rank)} 80%, white)` }}>{sel ? 'selected' : 'click to select'}</span>
          </span>
        </button>
        <ArrowRight size={14} className="shrink-0 text-[var(--fg-faint)] st-arrow" />
        <label className="sr-only" htmlFor={`map-${p.id}`}>{p.name} becomes</label>
        <select id={`map-${p.id}`} className="select !h-8 min-w-0 flex-1 text-[12px] st-map" value={value}
          onChange={(e) => act.mapPerson(p.id, e.target.value === 'auto' ? undefined : Number(e.target.value))}>
          <option value="auto">{mode === 'Selected face' ? (sel ? `Selected source (${nameOf(selectedSource) || '—'})` : 'Skip (not selected)') : 'By order'}</option>
          {sources.map((_, i) => <option key={i} value={i}>{nameOf(i)}</option>)}
          <option value="-1">Leave untouched</option>
        </select>
        <span className="flex shrink-0 flex-col gap-0.5 opacity-60 transition-opacity group-hover:opacity-100 focus-within:opacity-100">
          <button type="button" className="btn btn-ghost btn-sm btn-icon !h-6 !w-6" aria-label={`Rename ${p.name}`} title="Rename"
            onClick={() => { setDraft(p.named ? p.name : ''); setEditing(true); }} data-testid="person-rename"><Pencil size={12} /></button>
          <button type="button" className="btn btn-ghost btn-sm btn-icon !h-6 !w-6" aria-label={`Remove ${p.name}`} title="Remove this person (every captured angle)"
            onClick={() => act.removePerson(p)} data-testid="person-remove"><Trash2 size={12} /></button>
        </span>
        <div className="st-stats" data-testid="person-stats">
          {info?.pose && <span title="Pose of the captured face">{info.pose}</span>}
          {info?.width && info?.height ? <span title="Size of the captured face in pixels">{info.width}×{info.height}px</span> : null}
          {stat?.confidence != null && <span className="st-conf" data-tone={tone(stat.confidence)} title={`How comfortably this person's sampled detections sit inside the match distance (${stat.samples} samples in the range; 100% = identical, 0% = at the limit)`}>match {pct(stat.confidence)}</span>}
          {stat?.presence != null && <span title="Share of the render range this person is on screen (sampled)">on screen {pct(stat.presence)}</span>}
          {stat?.weak > 0 && <span className="st-weak" title="Sampled frames where this person is close to the match limit or to someone else">{stat.weak} weak</span>}
          {inFrame && <span className="st-here" title="Detected on the frame in the viewport">in frame</span>}
        </div>
      </>)}
      {sel && !editing && <PersonTools p={p} people={people} />}
    </div>
  );
});

// ── People: who is swapped, and into whom ────────────────────────────────────
export function PeoplePanel() {
  const view = useStudio(useShallow((s) => ({
    targetPersonIds: s.targetPersonIds, targetGroups: s.targetGroups, targetNames: s.targetNames, targetFaces: s.targetFaces, targetFacesInfo: s.targetFacesInfo,
    selectedTargetPersonId: s.selectedTargetPersonId, selTargetFace: s.selTargetFace, faceMapping: s.faceMapping,
  })));
  const sources = useStudio((s) => s.sources);
  const sourcesInfo = useStudio((s) => s.sourcesInfo);
  const selectedSource = useStudio((s) => s.selectedSource);
  const hasTargets = useStudio((s) => s.targets.length > 0);
  const busy = useStudio((s) => s.busy);
  const mode = useStudio((s) => s.settings?.face_detection_mode);
  const modes = useStudio((s) => s.meta?.face_detection_modes) || ['Selected face', 'All faces', 'First found'];
  const framePeople = useStudio((s) => s.preview?.personIds);
  const online = useRun((r) => r.online);
  const away = useAway();
  const list = useRef(null);
  const people = useMemo(() => peopleOf(view), [view]);
  const stats = usePersonStats(people);
  const act = useStudio.getState();

  const everyone = (value) => Object.fromEntries(people.map((p) => [p.id, value]));
  const swapMode = people.length > 1 ? 'Selected people' : undefined;
  const onKeyList = (e) => {
    const keys = { ArrowDown: 1, ArrowUp: -1 };
    if (!(e.key in keys) && e.key !== 'Home' && e.key !== 'End') return;
    const nav = Array.from(list.current?.querySelectorAll('[data-person-nav]') || []);
    const at = nav.indexOf(document.activeElement);
    if (at < 0) return;
    e.preventDefault();
    nav[e.key === 'Home' ? 0 : e.key === 'End' ? nav.length - 1 : Math.min(nav.length - 1, Math.max(0, at + keys[e.key]))]?.focus();
  };

  return (
    <Section id="people" title="People" accent={people.length ? `${people.length}` : undefined} data-testid="people"
      actions={<>
        <button type="button" className="btn btn-ghost btn-sm" title="Make every face on this frame a target person" onClick={() => act.captureFace({ all: true })}><Users size={14} /> All</button>
        <button type="button" className="btn btn-ghost btn-sm" disabled={busy === 'people' || !hasTargets} data-testid="people-autocapture"
          title="Scan the whole clip and capture everyone from their own most frontal frame (replaces the people here)"
          onClick={async () => { if (!people.length || await confirmFirst(RESCAN)) act.autoCapture(); }}>
          {busy === 'people' ? <Loader2 size={14} className="animate-spin" /> : <ScanSearch size={14} />} Scan
        </button>
        <button type="button" className="btn btn-ghost btn-sm btn-icon" disabled={busy === 'people' || !hasTargets} data-testid="people-facebank" aria-label="Face Bank: cluster everyone in the clip"
          title="Face Bank: scan the clip across scenes, cluster every face into people by likeness and use each one's best frame (replaces the people here)"
          onClick={async () => { if (!people.length || await confirmFirst({ title: 'Scan the clip with Face Bank?', facts: ['It clusters everyone in the clip into people and replaces the people you already have.'], verb: 'Scan' })) act.faceBank(); }}><Library size={14} /></button>
        {view.targetFaces.length > 1 && (
          <button type="button" className="btn btn-ghost btn-sm btn-icon" disabled={busy === 'people'} aria-label="Group the captured faces into people" title="Group the captured faces into people by likeness" data-testid="people-autogroup" onClick={() => act.autoGroup()}><Combine size={14} /></button>
        )}
        {people.length > 0 && <button type="button" className="btn btn-ghost btn-sm btn-icon" aria-label="Forget the target people" title="Forget the target people" onClick={() => act.clearPeople()}><Eraser size={14} /></button>}
      </>}>
      {!online && <div className="st-note st-note-warn mb-2"><WifiOff size={12} aria-hidden="true" /> {away}: people cannot be captured or mapped.</div>}
      <SettingSelect setting="face_detection_mode" label="Who gets swapped" options={[...modes, ...(modes.includes('Selected people') ? [] : ['Selected people'])]} />
      {people.length > 0 && (
        <div className="st-bulk-row" role="group" aria-label="Map every person" data-testid="people-bulk">
          <button type="button" className="btn btn-sm" disabled={!sources.length} data-testid="people-map-all"
            title={sources.length ? `Make every person become ${sourceNameAt({ sources, sourcesInfo }, selectedSource) || 'the selected source'}` : 'Add a source face first'}
            onClick={() => { act.mapPeople(everyone(selectedSource), { mode: swapMode }); notify(`Everyone becomes ${sourceNameAt({ sources, sourcesInfo }, selectedSource)}`, 'info'); }}><UserCheck size={12} /> All → selected</button>
          <button type="button" className="btn btn-sm" data-testid="people-swap-all" title="Swap everyone: each person takes the next cast face, by order"
            onClick={() => { act.mapPeople(everyone(null), { mode: swapMode }); notify('Everyone is swapped, by order', 'info'); }}><Shuffle size={12} /> Swap all</button>
          <button type="button" className="btn btn-sm" data-testid="people-skip-all" title="Leave every person as they are"
            onClick={() => { act.mapPeople(everyone(-1)); notify('Everyone is left untouched', 'info'); }}><UserX size={12} /> Leave all</button>
        </div>
      )}
      <div ref={list} className="mt-3 space-y-2" onKeyDown={onKeyList}>
        {people.map((p) => (
          <PersonRow key={p.id} p={p} people={people} view={view} mode={mode} stat={stats[p.id]} inFrame={!!framePeople?.some((id) => personOfPreviewId(people, view, id)?.id === p.id)}
            sources={sources} sourcesInfo={sourcesInfo} selectedSource={selectedSource} />
        ))}
        {!people.length && (
          <div className="rounded-xl border border-dashed border-[var(--rule-strong)] p-3 text-[12px] text-[var(--fg-dim)]">
            <Crosshair size={14} className="mr-1 inline text-[var(--accent-2)]" />
            Click a face on the viewport to make it a target person{mode && mode !== 'Selected face' && mode !== 'Selected people' ? ` — or keep “${mode}”, which needs no picking` : ''}.
          </div>
        )}
      </div>
    </Section>
  );
}
