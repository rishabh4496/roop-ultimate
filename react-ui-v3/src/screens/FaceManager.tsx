import { useCallback, useEffect, useMemo, useRef, useState, type CSSProperties, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent } from 'react';
import { Scan, ScanFace, ZoomIn, ZoomOut } from 'lucide-react';
import { create } from 'zustand';
import { useStudio } from '../engine/studio';
import { usePeople } from '../studio/usePeople';
import { mappedSource } from '../engine/models/people';
import type { Person } from '../engine/models/people';
import { confirmAuthorization } from '../engine/consent';
import { messageOf, postFile, postFiles, postJSON } from '../engine/api';
import { askFirst, confirmFirst } from '../state/ask';
import { setTransient, transientStore } from '../state/transientStore';
import { useCommands, useShortcuts, type Command, type ShortcutGroup } from '../shell/commands';
import { Coverage } from '../faces/Coverage';
import { Blend } from '../faces/Blend';
import { useMeta } from '../state/queries';
import { numIn, usePref } from '../engine/models/prefs';
import { Button, CheckBox, Empty, NumberInput, Pane, Select, Slider, Switch, Tabs, TextInput } from '../ui';
import './FaceManager.css';

interface BuilderReply { faces?: string[]; scores?: number[]; meta?: Array<Record<string, unknown>>; video?: string; frames?: number; removed?: number; path?: string; name?: string }

function BuilderFacePreview({ face, index, score, faceSize, frontality }: { face: string; index: number; score?: number; faceSize?: number; frontality?: number }) {
  const surface = useRef<HTMLButtonElement>(null);
  const drag = useRef<{ pointer: number; x: number; y: number; startX: number; startY: number } | null>(null);
  const dragged = useRef(false);
  const [view, setView] = useState({ scale: 1, x: 0, y: 0 });
  const zoomBy = useCallback((factor: number) => setView((current) => {
    const scale = Math.max(1, Math.min(8, current.scale * factor));
    return scale === 1 ? { scale, x: 0, y: 0 } : { ...current, scale };
  }), []);
  const reset = () => setView({ scale: 1, x: 0, y: 0 });
  const panTo = (x: number, y: number) => {
    const maxX = (surface.current?.clientWidth ?? 0) * (view.scale - 1) / 2;
    const maxY = (surface.current?.clientHeight ?? 0) * (view.scale - 1) / 2;
    setView((current) => ({ ...current, x: Math.max(-maxX, Math.min(maxX, x)), y: Math.max(-maxY, Math.min(maxY, y)) }));
  };
  // React listens to the wheel passively, and this one has to keep the page from zooming.
  useEffect(() => {
    const el = surface.current;
    if (!el) return;
    const roll = (e: WheelEvent) => { if (e.ctrlKey || e.metaKey) { e.preventDefault(); zoomBy(Math.exp(-e.deltaY * 0.0015)); } };
    el.addEventListener('wheel', roll, { passive: false });
    return () => el.removeEventListener('wheel', roll);
  }, [zoomBy]);
  const onPointerDown = (e: ReactPointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0 || view.scale <= 1) return;
    dragged.current = false;
    drag.current = { pointer: e.pointerId, x: view.x, y: view.y, startX: e.clientX, startY: e.clientY };
    e.currentTarget.setPointerCapture(e.pointerId);
  };
  const onPointerMove = (e: ReactPointerEvent<HTMLButtonElement>) => {
    const start = drag.current;
    if (!start || start.pointer !== e.pointerId) return;
    if (Math.abs(e.clientX - start.startX) > 3 || Math.abs(e.clientY - start.startY) > 3) dragged.current = true;
    panTo(start.x + e.clientX - start.startX, start.y + e.clientY - start.startY);
  };
  const finishPan = () => { drag.current = null; };
  const onKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key === '+' || e.key === '=') { e.preventDefault(); zoomBy(1.25); }
    else if (e.key === '-') { e.preventDefault(); zoomBy(0.8); }
    else if (e.key === '0') { e.preventDefault(); reset(); }
    else if (view.scale > 1 && e.key.startsWith('Arrow')) {
      e.preventDefault();
      const step = e.shiftKey ? 120 : 30;
      panTo(view.x + (e.key === 'ArrowLeft' ? step : e.key === 'ArrowRight' ? -step : 0), view.y + (e.key === 'ArrowUp' ? step : e.key === 'ArrowDown' ? -step : 0));
    }
  };
  return <section className="fm-face-preview" aria-label={`Selected builder face ${index + 1}`}>
    <header><strong>Face {index + 1} of builder</strong><div className="flex items-center gap-1"><Button size="sm" aria-label="Zoom out" disabled={view.scale <= 1} onClick={() => zoomBy(0.8)}><ZoomOut aria-hidden="true" /></Button><Button size="sm" aria-label="Fit to view" onClick={reset}>{Math.round(view.scale * 100)}%</Button><Button size="sm" aria-label="Zoom in" onClick={() => zoomBy(1.25)}><ZoomIn aria-hidden="true" /></Button></div></header>
    <button ref={surface} type="button" className="fm-face-preview-surface" aria-label={`Selected face ${index + 1}. Click to toggle zoom, Ctrl+wheel, or drag to pan when zoomed.`} onClick={() => { if (dragged.current) { dragged.current = false; return; } if (view.scale > 1) reset(); else zoomBy(2.5); }} onKeyDown={onKeyDown} onPointerDown={onPointerDown} onPointerMove={onPointerMove} onPointerUp={finishPan} onPointerCancel={finishPan}>
      <img src={face} alt="" draggable={false} style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})` }} />
    </button>
    <dl><div><dt>Quality</dt><dd>{typeof score === 'number' ? `${(score * 100).toFixed(0)}%` : 'Not reported'}</dd></div><div><dt>Face size</dt><dd>{typeof faceSize === 'number' ? `${faceSize}px` : 'Not reported'}</dd></div><div><dt>Frontality</dt><dd>{typeof frontality === 'number' ? `${Math.round(frontality * 100)}%` : 'Not reported'}</dd></div></dl>
    <p className="fm-muted"><Scan aria-hidden="true" /> Click to toggle zoom; use Ctrl/Cmd+wheel, drag while zoomed, or + / − / 0 and arrow keys.</p>
  </section>;
}
interface BuilderState { faces: string[]; scores: number[]; meta: Array<Record<string, unknown>>; video: string; frames: number }
const FACE_SHORTCUTS: ShortcutGroup[] = [{ title: 'Face Manager', items: [{ keys: ['A'], label: 'Auto-capture people from the selected clip' }, { keys: ['B'], label: 'Open the faceset builder' }] }];
const EMPTY: BuilderState = { faces: [], scores: [], meta: [], video: '', frames: 0 };
// Only the reply that adds a clip names it, so the clip stays until the builder is cleared.
const takeBuilder = (r: BuilderReply, held: BuilderState): BuilderState => ({ faces: Array.isArray(r.faces) ? r.faces : [], scores: Array.isArray(r.scores) ? r.scores : [], meta: Array.isArray(r.meta) ? r.meta : [], video: r.video || held.video, frames: Number(r.frames) || held.frames });
/** The engine keeps the faces while other tabs and pages are open, so this does too. */
const useBuilder = create<BuilderState>()(() => EMPTY);

function scopeLine(): string {
  const s = useStudio.getState();
  return `Target clip: ${s.targets[s.selectedTarget]?.name || 'no clip selected'}; cast photos: ${s.sourcesInfo.map((i) => i.name).join(', ') || 'none yet'}.`;
}

function PeopleDesk() {
  const people = usePeople();
  const sources = useStudio((s) => s.sources);
  const sourcesInfo = useStudio((s) => s.sourcesInfo);
  const targets = useStudio((s) => s.targets);
  const selectedTarget = useStudio((s) => s.selectedTarget);
  const targetMediaId = useStudio((s) => s.targetMediaId);
  const busy = useStudio((s) => s.busy);
  const mapping = useStudio((s) => s.faceMapping);
  const [mergeFrom, setMergeFrom] = useState('');
  const [mergeInto, setMergeInto] = useState('');
  const [nameDraft, setNameDraft] = useState<Record<string, string>>({});

  const authorised = async (what: string) => await confirmAuthorization(what, [scopeLine()]);
  const autoCapture = () => {
    if (!targetMediaId) return;
    const id = targetMediaId;
    askFirst({ title: 'Scan and replace the captured people?', facts: ['Scans this clip and replaces the current target people and angles.'], verb: 'Scan', digest: () => `${useStudio.getState().targetMediaId}:${useStudio.getState().targetPersonIds.length}`,
      run: async () => { if (useStudio.getState().targetMediaId === id && await authorised('scanning this clip for target faces')) await useStudio.getState().autoCapture(); },
    });
  };
  const autoGroup = () => {
    if (!targetMediaId) return;
    const id = targetMediaId;
    askFirst({ title: 'Re-group the captured faces?', facts: ['The current face groups will be replaced by the engine clustering result.'], verb: 'Re-group', digest: () => `${useStudio.getState().targetMediaId}:${useStudio.getState().targetPersonIds.length}`,
      run: async () => { if (useStudio.getState().targetMediaId === id && await authorised('grouping captured faces')) await useStudio.getState().autoGroup(); },
    });
  };
  const captureFace = async (person: Person) => {
    if (!await authorised('using this frame as a target face')) return;
    await useStudio.getState().captureFace({ faceIndex: person.faceIndex });
  };
  const addAngle = async (person: Person, scan: boolean) => {
    if (!await authorised(scan ? `finding more angles of ${person.name}` : `adding an angle of ${person.name}`)) return;
    if (scan) await useStudio.getState().findAngles(person); else await useStudio.getState().addAngle(person);
  };
  const remove = (person: Person) => {
    const id = targetMediaId;
    askFirst({ title: `Remove ${person.name} from this clip?`, facts: [`Removes ${person.faceIndices.length} captured angle${person.faceIndices.length === 1 ? '' : 's'} and its mapping.`, 'This does not delete source photos from the cast.'], verb: 'Remove', digest: () => `${useStudio.getState().targetMediaId}:${person.id}:${person.faceIndices.join(',')}`,
      run: async () => { if (useStudio.getState().targetMediaId === id) await useStudio.getState().removePerson(person); },
    });
  };
  const merge = () => {
    const from = people.find((p) => String(p.id) === mergeFrom) || null;
    const into = people.find((p) => String(p.id) === mergeInto) || null;
    if (!from || !into || from.id === into.id) return;
    const id = targetMediaId;
    askFirst({ title: `Merge ${from.name} into ${into.name}?`, facts: [`All ${from.faceIndices.length} captured angle${from.faceIndices.length === 1 ? '' : 's'} of ${from.name} will be assigned to ${into.name}.`], verb: 'Merge', digest: () => `${useStudio.getState().targetMediaId}:${from.id}:${into.id}`,
      run: async () => { if (useStudio.getState().targetMediaId === id) await useStudio.getState().mergePerson(from, into); },
    });
  };
  const values = (person: Person) => {
    const from = mappedSource({ faceMapping: mapping, sourcesInfo }, person.id);
    return from === null ? 'auto' : String(from);
  };
  const chooseSource = (person: Person, value: string) => useStudio.getState().mapPerson(person.id, value === 'auto' ? undefined : value === 'skip' ? -1 : Number(value));

  if (!targets.length) return <Empty title="Add a clip first" icon={ScanFace}><Button onClick={() => { window.location.hash = '#/studio'; }}>Open Studio</Button></Empty>;
  return <div className="fm-people">
    <div className="fm-target"><Select label="Clip" value={String(selectedTarget)} onChange={(v) => { void useStudio.getState().selectTarget(Number(v)); }} options={targets.map((t, i) => ({ value: String(i), label: t.name }))} />
      <Button busy={busy === 'people'} disabled={!targetMediaId} why="Open a clip first" onClick={() => { void autoCapture(); }}>Auto-capture</Button>
      <Button busy={busy === 'people'} disabled={!people.length} why="Capture at least one face first" onClick={() => { void autoGroup(); }}>Auto-cluster</Button>
    </div>
    {!people.length ? <Empty title="No target people captured" icon={ScanFace}>Auto-capture finds people across the clip. Or choose a frame in Studio and use a face directly.</Empty> : <div className="fm-person-list">{people.map((person) => <section className="fm-person" key={String(person.id)}>
      {person.thumb ? <img src={person.thumb} alt={`${person.name} captured face`} /> : <span className="fm-face-empty">No preview</span>}
      <div className="fm-person-body"><div className="fm-person-title"><TextInput label={`Name for ${person.name}`} value={nameDraft[String(person.id)] ?? person.name} onChange={(name) => { const id = String(person.id); setNameDraft((draft) => ({ ...draft, [id]: name })); }} onCommit={(name) => { const id = String(person.id); const clean = name.trim(); if (clean && clean !== person.name) void useStudio.getState().renamePerson(person, clean).finally(() => setNameDraft((draft) => { const next = { ...draft }; delete next[id]; return next; })); else setNameDraft((draft) => { const next = { ...draft }; delete next[id]; return next; }); }} /><span className="fm-count">{person.faceIndices.length} angle{person.faceIndices.length === 1 ? '' : 's'}</span></div>
        <Select label={`Source for ${person.name}`} value={values(person)} onChange={(v) => chooseSource(person, v)} options={[{ value: 'auto', label: 'Choose automatically' }, { value: 'skip', label: 'Leave this person unchanged' }, ...sources.map((_, i) => ({ value: String(i), label: sourcesInfo[i]?.name || `Source ${i + 1}` }))]} />
        <div className="fm-actions"><Button size="sm" onClick={() => { useStudio.getState().selectPerson(person.id, person.faceIndex); }}>Select person</Button><Button size="sm" onClick={() => { void captureFace(person); }}>Use face</Button><Button size="sm" onClick={() => { void addAngle(person, false); }}>Add angle</Button><Button size="sm" busy={busy === `angles:${person.id}`} onClick={() => { void addAngle(person, true); }}>Find angles</Button><Button size="sm" variant="danger" onClick={() => { void remove(person); }}>Remove face</Button></div>
      </div>
    </section>)}</div>}
    {people.length > 1 && <div className="fm-merge"><Select label="Merge person" value={mergeFrom} onChange={setMergeFrom} options={people.map((p) => ({ value: String(p.id), label: p.name }))} /><Select label="Into person" value={mergeInto} onChange={setMergeInto} options={people.filter((p) => String(p.id) !== mergeFrom).map((p) => ({ value: String(p.id), label: p.name }))} /><Button onClick={() => { void merge(); }} disabled={!mergeFrom || !mergeInto} why="Choose two different people">Merge</Button></div>}
  </div>;
}

function FacePairs() {
  const people = usePeople();
  const sources = useStudio((s) => s.sources);
  const mapping = useStudio((s) => s.faceMapping);
  const info = useStudio((s) => s.sourcesInfo);
  if (!people.length || !sources.length) return <Empty title={!people.length ? 'Capture people to pair faces' : 'Add source face photos'} icon={ScanFace}>Every row maps one clip person to a cast source, automatic selection, or leave unchanged.</Empty>;
  return <div className="fm-pairs">{people.map((person) => { const mapped = mappedSource({ faceMapping: mapping, sourcesInfo: info }, person.id); return <div className="fm-pair" key={String(person.id)}><span>{person.name}</span><Select hideLabel label={`Pair ${person.name} with`} value={mapped === null ? 'auto' : mapped === -1 ? 'skip' : String(mapped)} onChange={(v) => useStudio.getState().mapPerson(person.id, v === 'auto' ? undefined : v === 'skip' ? -1 : Number(v))} options={[{ value: 'auto', label: 'Automatic' }, { value: 'skip', label: 'Leave unchanged' }, ...sources.map((_, i) => ({ value: String(i), label: info[i]?.name || `Source ${i + 1}` }))]} /></div>; })}</div>;
}

function Builder() {
  const state = useBuilder();
  const take = (reply: BuilderReply) => useBuilder.setState(takeBuilder(reply, useBuilder.getState()));
  const faceList = useRef<HTMLDivElement>(null);
  const [busy, setBusy] = useState('');
  const [threshold, setThreshold] = useState(0.35);
  const [detector, setDetector] = useState('scrfd');
  const [restore, setRestore] = useState(false);
  const [picked, setPicked] = useState<Set<number>>(() => new Set());
  const [anchor, setAnchor] = useState(0);
  const [focusIndex, setFocusIndex] = useState(0);
  const [thumb, setThumb] = usePref('facemgr.thumb', 180, numIn(120, 320));
  const meta = useMeta().data;
  const frameRange = useRef<HTMLInputElement>(null);
  const frameImage = useRef<HTMLImageElement>(null);
  const photos = useRef<HTMLInputElement>(null);
  const fsz = useRef<HTMLInputElement>(null);
  const [result, setResult] = useState('');
  const [error, setError] = useState('');
  const faces = useStudio((s) => s.sourcesInfo.length);
  const setFrame = (frame: number) => setTransient({ playheadFrame: Math.max(1, Math.min(state.frames || 1, Math.round(frame))) });

  useEffect(() => {
    let alive = true;
    void postJSON<BuilderReply>('/api/facemgr/remove', { index: -1 }).then((reply) => {
      if (alive && Array.isArray(reply.faces)) useBuilder.setState(takeBuilder(reply, useBuilder.getState()));
    }).catch(() => undefined);
    return () => { alive = false; };
  }, []);

  useEffect(() => {
    if (!state.video || !state.frames) return;
    const update = (frame: number) => {
      const safe = Math.max(1, Math.min(state.frames, Math.round(frame || 1)));
      if (frameRange.current) frameRange.current.value = String(safe);
      if (frameImage.current) frameImage.current.src = `/api/facemgr/frame?frame=${safe}`;
    };
    update(transientStore.getState().playheadFrame);
    return transientStore.subscribe((s) => s.playheadFrame, update);
  }, [state.video, state.frames]);

  const askConsent = (operation: string, facts: string[]) => confirmAuthorization(operation, facts);
  const add = (files: File[]) => {
    if (!files.length || busy) return;
    let started = false;
    void askConsent('building the face set from these files', files.map((f) => f.name)).then((allowed) => {
      if (!allowed) return undefined;
      started = true;
      setBusy('add'); setError(''); setResult('');
      return postFiles<BuilderReply>('/api/facemgr/add', files, { detector, restore: String(restore) }, { timeout: 0 }).then((reply) => { take(reply); setPicked(new Set()); });
    }).catch((e: unknown) => setError(messageOf(e))).finally(() => { if (started) setBusy(''); });
  };
  const update = (route: string, body: Record<string, unknown>, label: string): Promise<void> => {
    setBusy(label); setError(''); setResult('');
    return postJSON<BuilderReply>(route, body, { timeout: 0 })
      .then((reply) => { if (route === '/api/facemgr/clear') useBuilder.setState(EMPTY); take(reply); })
      .catch((e: unknown) => { setError(messageOf(e)); throw e; })
      .finally(() => setBusy((current) => (current === label ? '' : current)));
  };
  const cut = async () => {
    if (!state.frames || busy) return;
    const frame = Math.max(1, Math.min(state.frames, Math.round(transientStore.getState().playheadFrame || 1)));
    if (!await askConsent(`cutting faces from frame ${frame}`, [state.video])) return;
    await update('/api/facemgr/cut', { frame, detector, restore }, 'cut').then(() => setPicked(new Set())).catch(() => undefined);
  };
  const remove = (index: number) => {
    const size = state.faces.length;
    askFirst({ title: 'Remove this face from the builder?', facts: ['The selected thumbnail, score, and embedding will be removed from the current face set.'], verb: 'Remove', digest: () => `${size}:${index}`,
      run: async () => { if (state.faces.length === size) { await update('/api/facemgr/remove', { index }, 'remove'); setPicked(new Set()); } },
    });
  };
  const prune = () => {
    const size = state.faces.length;
    const limit = threshold;
    askFirst({ title: 'Prune low scoring faces?', facts: [`Removes every builder face below ${limit.toFixed(2)} quality.`, 'This changes only the current builder set.'], verb: 'Prune', digest: () => `${size}:${limit}`,
      run: async () => { if (state.faces.length === size && threshold === limit) { await update('/api/facemgr/prune', { threshold: limit }, 'prune'); setPicked(new Set()); } },
    });
  };
  const clear = () => {
    const size = state.faces.length;
    askFirst({ title: 'Clear the face set builder?', facts: [`Removes all ${size} current builder faces and the uploaded clip.`], verb: 'Clear', digest: () => String(size),
      run: async () => { if (state.faces.length === size) { await update('/api/facemgr/clear', {}, 'clear'); setPicked(new Set()); } },
    });
  };
  const removeMany = async (indices: number[]) => {
    const valid = [...new Set(indices)].filter((index) => index >= 0 && index < state.faces.length).sort((a, b) => b - a);
    if (!valid.length || busy) return;
    if (!await confirmFirst({ title: valid.length === 1 ? `Remove face ${valid[0]! + 1}?` : `Remove ${valid.length} faces?`, verb: 'Remove' })) return;
    setBusy('remove'); setError('');
    // Every answer is shown at once: if a later one fails, the numbers on screen still match the engine's.
    let removing = Promise.resolve();
    for (const index of valid) removing = removing.then(() => postJSON<BuilderReply>('/api/facemgr/remove', { index }, { timeout: 0 })).then(take);
    void removing.catch((e: unknown) => setError(messageOf(e))).then(() => { setPicked(new Set()); setBusy(''); });
  };
  const build = () => {
    if (!state.faces.length || busy) return;
    let started = false;
    void askConsent('saving this face set', [`${state.faces.length} face images`, ...state.faces.slice(0, 3).map((_, i) => `Face ${i + 1}`)]).then((allowed) => {
      if (!allowed) return undefined;
      started = true;
      setBusy('build'); setError('');
      return postJSON<{ path: string; name: string }>('/api/facemgr/build', {}).then((r) => setResult(`${r.name} · ${r.path}`));
    }).catch((e: unknown) => setError(messageOf(e))).finally(() => { if (started) setBusy(''); });
  };
  const openFaceset = (file: File | undefined) => {
    if (!file || busy) return;
    setBusy('faceset'); setError('');
    void postFile<BuilderReply>('/api/facemgr/faceset', file).then((reply) => { take(reply); setPicked(new Set()); setResult(''); }).catch((e: unknown) => setError(messageOf(e))).finally(() => setBusy((current) => (current === 'faceset' ? '' : current)));
  };
  const lowQuality = state.faces.map((_, index) => index).filter((index) => typeof state.scores[index] === 'number' && state.scores[index]! < threshold);
  const selectFace = (index: number, e: ReactMouseEvent<HTMLElement>) => {
    setFocusIndex(index);
    if (e.shiftKey) {
      const low = Math.min(anchor, index);
      const high = Math.max(anchor, index);
      setPicked(new Set(Array.from({ length: high - low + 1 }, (_, i) => low + i)));
    } else if (e.ctrlKey || e.metaKey) {
      setPicked((current) => {
        const next = new Set(current);
        if (next.has(index)) next.delete(index); else next.add(index);
        return next;
      });
      setAnchor(index);
    } else {
      setPicked(new Set([index]));
      setAnchor(index);
    }
    e.currentTarget.focus();
  };
  const onGridKey = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    if (e.target !== e.currentTarget && !(e.target instanceof HTMLElement && e.target.dataset.faceSelect !== undefined)) return;
    if (!state.faces.length) return;
    const grid = faceList.current;
    const first = grid?.firstElementChild;
    const columns = grid && first instanceof HTMLElement ? Math.max(1, Math.round(grid.clientWidth / (first.getBoundingClientRect().width + 8))) : 1;
    const delta = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -columns, ArrowDown: columns }[e.key];
    if (delta !== undefined) {
      e.preventDefault();
      const next = Math.max(0, Math.min(state.faces.length - 1, focusIndex + delta));
      setFocusIndex(next);
      if (e.shiftKey) setPicked(new Set(Array.from({ length: Math.abs(next - anchor) + 1 }, (_, i) => Math.min(next, anchor) + i)));
      else { setAnchor(next); setPicked(new Set([next])); }
      document.getElementById(`fm-builder-face-${next}`)?.focus();
    } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'a') { e.preventDefault(); setPicked(new Set(state.faces.map((_, i) => i))); }
    else if (e.key === 'Delete' || e.key === 'Backspace') { e.preventDefault(); void removeMany(picked.size ? [...picked] : [focusIndex]); }
    else if (e.key === 'Escape') setPicked(new Set());
  };
  return <div className="fm-builder">
    <div className="grid gap-2 sm:grid-cols-2"><Select label="Detector" value={detector} options={(meta?.detector_engines?.length ? meta.detector_engines : ['scrfd']).map((value) => ({ value, label: value }))} onChange={setDetector} /><Switch label="Restore faces" checked={restore} onChange={setRestore} /></div>
    <div className="fm-builder-actions"><input ref={photos} className="sr-only" type="file" multiple accept="image/*,video/*" aria-label="Add face images or a clip" onChange={(e) => { void add(Array.from(e.target.files || [])); e.target.value = ''; }} /><input ref={fsz} className="sr-only" type="file" accept=".fsz,.fsz3d" aria-label="Open faceset file" onChange={(e) => { void openFaceset(e.target.files?.[0]); e.target.value = ''; }} />
      <Button busy={busy === 'add'} disabled={!!busy && busy !== 'add'} onClick={() => photos.current?.click()}>Add images or a clip</Button><Button busy={busy === 'faceset'} disabled={!!busy && busy !== 'faceset'} onClick={() => fsz.current?.click()}>Open .fsz</Button><Button busy={busy === 'build'} variant="key" disabled={!state.faces.length || (!!busy && busy !== 'build')} why="Add face images first" onClick={() => { void build(); }}>Build .fsz</Button><Button variant="danger" disabled={!state.faces.length || !!busy} why="The builder is empty" onClick={() => { void clear(); }}>Clear builder</Button>
    </div>
    {state.video && state.frames > 0 && <div className="fm-video"><img ref={frameImage} alt="Face Manager clip frame" /><div className="fm-video-controls"><Button size="sm" aria-label="−1, previous frame" onClick={() => setFrame(transientStore.getState().playheadFrame - 1)}>−1</Button><input ref={frameRange} className="fm-frame" type="range" min={1} max={state.frames} defaultValue={1} aria-label="Clip frame" onInput={(e) => setFrame(Number(e.currentTarget.value))} /><Button size="sm" aria-label="+1, next frame" onClick={() => setFrame(transientStore.getState().playheadFrame + 1)}>+1</Button><Button size="sm" busy={busy === 'cut'} disabled={!!busy && busy !== 'cut'} onClick={() => { void cut(); }}>Cut faces from frame</Button></div></div>}
    <div className="fm-prune"><NumberInput label="Minimum face quality" value={threshold} min={0} max={1} step={0.01} onCommit={setThreshold} /><Button size="sm" busy={busy === 'prune'} disabled={!state.faces.length || !!busy} onClick={() => { void prune(); }}>Prune below threshold</Button></div>
    {busy && <p role="status">{busy === 'add' ? 'Reading faces…' : `${busy} in progress…`}</p>}
    {error && <p className="fm-error" role="alert">Face set operation failed: {error}</p>}
    {result && <p className="fm-success" role="status">Built {result}</p>}
    {!state.faces.length && !busy ? <Empty title="Face set builder is empty" icon={ScanFace}>Add photos of one person or a clip, review the detected faces, then build an .fsz file.</Empty> : <><Coverage<BuilderReply> count={state.faces.length} onReply={take} onPick={(i) => { setFocusIndex(i); const card = faceList.current?.children[i]; if (card instanceof HTMLElement) { card.scrollIntoView({ block: 'nearest' }); card.querySelector<HTMLButtonElement>('[data-face-select]')?.focus(); } }} /><div className="fm-builder-select"><span aria-live="polite">{picked.size} of {state.faces.length} selected</span><Button size="sm" onClick={() => setPicked(new Set(state.faces.map((_, i) => i)))}>Select all</Button><Button size="sm" disabled={!picked.size} onClick={() => setPicked(new Set())}>Clear selection</Button><Button size="sm" onClick={() => setPicked(new Set(state.faces.map((_, i) => i).filter((i) => !picked.has(i))))}>Invert</Button><Button size="sm" disabled={!lowQuality.length} onClick={() => setPicked(new Set(lowQuality))}>Below {threshold.toFixed(2)} · {lowQuality.length}</Button><Button size="sm" disabled={!picked.size || picked.size === state.faces.length || !!busy} onClick={() => { void removeMany(state.faces.map((_, i) => i).filter((i) => !picked.has(i))); }}>Keep only selected</Button><Button size="sm" variant="danger" disabled={!picked.size || !!busy} onClick={() => { void removeMany([...picked]); }}>Remove selected</Button></div><Slider label="Thumbnail size" value={thumb} min={120} max={320} step={20} format={(value) => `${value}px`} onCommit={setThumb} /><p className="fm-muted">Click a face to select it; use Shift or Ctrl/Cmd to extend selection, arrows to move, Delete to remove, or Ctrl/Cmd+A to select all.</p><div ref={faceList} className="fm-builder-grid" style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${thumb}px, 1fr))`, '--face': `${Math.round(thumb * 0.4)}px` } as CSSProperties} role="toolbar" aria-label="Builder faces" tabIndex={0} onKeyDown={onGridKey}>{state.faces.map((face, index) => <article id={`fm-builder-face-${index}`} className={`fm-builder-face ${picked.has(index) ? 'selected' : ''}`} key={`${face.slice(0, 40)}-${index}`}><button type="button" data-face-select aria-label={`Select face ${index + 1}`} aria-pressed={picked.has(index)} onClick={(e) => selectFace(index, e)}><img src={face} alt={`Builder face ${index + 1}`} /></button><div><strong>Face {index + 1}</strong><span>{typeof state.scores[index] === 'number' ? `Quality ${(state.scores[index]! * 100).toFixed(0)}%` : 'Quality not reported'}{typeof state.meta[index]?.face_px === 'number' ? ` · ${state.meta[index]?.face_px}px` : ''}{typeof state.meta[index]?.frontality === 'number' ? ` · frontal ${Math.round(Number(state.meta[index]?.frontality) * 100)}%` : ''}</span><CheckBox label={`Select face ${index + 1}`} checked={picked.has(index)} onChange={(checked) => { setFocusIndex(index); setAnchor(index); setPicked((old) => { const next = new Set(old); if (checked) next.add(index); else next.delete(index); return next; }); }} /><Button size="sm" variant="danger" onClick={() => { void remove(index); }}>Remove face</Button></div></article>)}</div>{state.faces[focusIndex] && <BuilderFacePreview key={`${focusIndex}:${state.faces[focusIndex]}`} face={state.faces[focusIndex]!} index={focusIndex} score={state.scores[focusIndex]} faceSize={typeof state.meta[focusIndex]?.face_px === 'number' ? Number(state.meta[focusIndex]?.face_px) : undefined} frontality={typeof state.meta[focusIndex]?.frontality === 'number' ? Number(state.meta[focusIndex]?.frontality) : undefined} />}</>}
    {faces > 0 && <p className="fm-muted">The cast currently contains {faces} saved source entr{faces === 1 ? 'y' : 'ies'}.</p>}
  </div>;
}

export default function FaceManager() {
  const sources = useStudio((s) => s.sources);
  const busy = useStudio((s) => s.busy === 'sources');
  const photoInput = useRef<HTMLInputElement>(null);
  const [tab, setTab] = useState<'people' | 'pairs' | 'builder' | 'blend'>('people');
  const addPhotos = async (files: File[]) => {
    if (!files.length) return;
    if (!await confirmAuthorization('adding these source face photos to the cast', files.map((f) => f.name))) return;
    await useStudio.getState().addSources(files);
  };
  const captureAll = useCallback(async () => {
    if (!await confirmFirst({ title: 'Capture every face in this clip?', facts: [scopeLine()], verb: 'Capture', safe: true })) return;
    if (!await confirmAuthorization('capturing every face from the current clip', [scopeLine()])) return;
    await useStudio.getState().captureFace({ all: true });
  }, []);
  const commands = useMemo<Command[]>(() => [
    { id: 'faces.capture', label: 'Capture every face in the clip', group: 'Face Manager', run: () => { void captureAll(); } },
    { id: 'faces.builder', label: 'Open the faceset builder', group: 'Face Manager', run: () => setTab('builder') },
    { id: 'faces.blend', label: 'Blend identities into a new faceset', group: 'Face Manager', run: () => setTab('blend'), keywords: ['morph', 'mix'] },
  ], [captureAll]);
  useCommands(commands); useShortcuts(FACE_SHORTCUTS);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.altKey || e.ctrlKey || e.metaKey || e.shiftKey || e.defaultPrevented) return;
      if (e.target instanceof HTMLElement && e.target.closest('input,select,textarea,[contenteditable="true"],[role="slider"],[role="combobox"],[role="menu"],[role="dialog"],dialog[open],[popover]:popover-open')) return;
      const key = e.key.toLowerCase();
      if (key === 'a') { e.preventDefault(); void captureAll(); }
      else if (key === 'b') { e.preventDefault(); setTab('builder'); }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [captureAll]);
  return <div className="screen-faces" data-testid="face-manager">
    <header className="fm-head"><div><h1>Face Manager</h1><p>Build the cast, group people in a clip, and pair each person with a source.</p></div><div className="fm-head-actions"><input ref={photoInput} className="sr-only" type="file" multiple accept="image/*,.fsz,.fsz3d" aria-label="Add source face photos" onChange={(e) => { void addPhotos(Array.from(e.target.files || [])); e.target.value = ''; }} /><Button icon={ScanFace} busy={busy} onClick={() => photoInput.current?.click()}>Add source photos</Button><Button onClick={() => { window.location.hash = '#/studio'; }}>Open Studio</Button></div></header>
    <Tabs label="Face Manager" tabs={[{ id: 'people', label: 'People and angles' }, { id: 'pairs', label: 'Face pairs' }, { id: 'builder', label: 'Faceset builder' }, { id: 'blend', label: 'Blend identities' }]} value={tab} onChange={setTab}>
      {tab === 'people' && <Pane title="People in the clip" className="fm-pane" padded={false}><PeopleDesk /></Pane>}
      {tab === 'pairs' && <Pane title="Face pairs" className="fm-pane"><FacePairs /></Pane>}
      {tab === 'builder' && <Pane title="Faceset builder" className="fm-pane"><Builder /></Pane>}
      {tab === 'blend' && <Pane title="Blend identities" className="fm-pane"><Blend /></Pane>}
    </Tabs>
    {!sources.length && <p className="fm-next">Add one or more source photos to the Studio cast, then capture people in a clip to make face pairs.</p>}
  </div>;
}
