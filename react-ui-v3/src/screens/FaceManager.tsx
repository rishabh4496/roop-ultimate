import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ScanFace } from 'lucide-react';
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
import { Button, Empty, NumberInput, Pane, Select, TextInput } from '../ui';
import './FaceManager.css';

interface BuilderReply { faces?: string[]; scores?: number[]; meta?: Array<Record<string, unknown>>; video?: string; frames?: number; removed?: number; path?: string; name?: string }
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
  return <div className="fm-pairs">{people.map((person) => { const mapped = mappedSource({ faceMapping: mapping, sourcesInfo: info }, person.id); return <div className="fm-pair" key={String(person.id)}><span>{person.name}</span><Select label={`Pair ${person.name} with`} value={mapped === null ? 'auto' : mapped === -1 ? 'skip' : String(mapped)} onChange={(v) => useStudio.getState().mapPerson(person.id, v === 'auto' ? undefined : v === 'skip' ? -1 : Number(v))} options={[{ value: 'auto', label: 'Automatic' }, { value: 'skip', label: 'Leave unchanged' }, ...sources.map((_, i) => ({ value: String(i), label: info[i]?.name || `Source ${i + 1}` }))]} /></div>; })}</div>;
}

function Builder() {
  const state = useBuilder();
  const take = (reply: BuilderReply) => useBuilder.setState(takeBuilder(reply, useBuilder.getState()));
  const faceList = useRef<HTMLDivElement>(null);
  const [busy, setBusy] = useState('');
  const [threshold, setThreshold] = useState(0.35);
  const frameRange = useRef<HTMLInputElement>(null);
  const frameImage = useRef<HTMLImageElement>(null);
  const photos = useRef<HTMLInputElement>(null);
  const fsz = useRef<HTMLInputElement>(null);
  const [result, setResult] = useState('');
  const [error, setError] = useState('');
  const faces = useStudio((s) => s.sourcesInfo.length);
  const setFrame = (frame: number) => setTransient({ playheadFrame: Math.max(1, Math.min(state.frames || 1, Math.round(frame))) });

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
      return postFiles<BuilderReply>('/api/facemgr/add', files, { detector: 'scrfd', restore: 'false' }, { timeout: 0 }).then(take);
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
    await update('/api/facemgr/cut', { frame, detector: 'scrfd', restore: false }, 'cut').catch(() => undefined);
  };
  const remove = (index: number) => {
    const size = state.faces.length;
    askFirst({ title: 'Remove this face from the builder?', facts: ['The selected thumbnail, score, and embedding will be removed from the current face set.'], verb: 'Remove', digest: () => `${size}:${index}`,
      run: async () => { if (state.faces.length === size) await update('/api/facemgr/remove', { index }, 'remove'); },
    });
  };
  const prune = () => {
    const size = state.faces.length;
    const limit = threshold;
    askFirst({ title: 'Prune low scoring faces?', facts: [`Removes every builder face below ${limit.toFixed(2)} quality.`, 'This changes only the current builder set.'], verb: 'Prune', digest: () => `${size}:${limit}`,
      run: async () => { if (state.faces.length === size && threshold === limit) await update('/api/facemgr/prune', { threshold: limit }, 'prune'); },
    });
  };
  const clear = () => {
    const size = state.faces.length;
    askFirst({ title: 'Clear the face set builder?', facts: [`Removes all ${size} current builder faces and the uploaded clip.`], verb: 'Clear', digest: () => String(size),
      run: async () => { if (state.faces.length === size) await update('/api/facemgr/clear', {}, 'clear'); },
    });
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
    void postFile<BuilderReply>('/api/facemgr/faceset', file).then((reply) => { take(reply); setResult(''); }).catch((e: unknown) => setError(messageOf(e))).finally(() => setBusy((current) => (current === 'faceset' ? '' : current)));
  };
  return <div className="fm-builder">
    <div className="fm-builder-actions"><input ref={photos} className="sr-only" type="file" multiple accept="image/*,video/*" aria-label="Add face images or a clip" onChange={(e) => { void add(Array.from(e.target.files || [])); e.target.value = ''; }} /><input ref={fsz} className="sr-only" type="file" accept=".fsz,.fsz3d" aria-label="Open faceset file" onChange={(e) => { void openFaceset(e.target.files?.[0]); e.target.value = ''; }} />
      <Button busy={busy === 'add'} disabled={!!busy && busy !== 'add'} onClick={() => photos.current?.click()}>Add images or a clip</Button><Button busy={busy === 'faceset'} disabled={!!busy && busy !== 'faceset'} onClick={() => fsz.current?.click()}>Open .fsz</Button><Button busy={busy === 'build'} variant="key" disabled={!state.faces.length || (!!busy && busy !== 'build')} why="Add face images first" onClick={() => { void build(); }}>Build .fsz</Button><Button variant="danger" disabled={!state.faces.length || !!busy} why="The builder is empty" onClick={() => { void clear(); }}>Clear builder</Button>
    </div>
    {state.video && state.frames > 0 && <div className="fm-video"><img ref={frameImage} alt={`Face Manager clip frame`} /><div className="fm-video-controls"><Button size="sm" aria-label="Previous frame" onClick={() => setFrame(transientStore.getState().playheadFrame - 1)}>−1</Button><input ref={frameRange} className="fm-frame" type="range" min={1} max={state.frames} defaultValue={1} aria-label="Clip frame" onInput={(e) => setFrame(Number(e.currentTarget.value))} /><Button size="sm" aria-label="Next frame" onClick={() => setFrame(transientStore.getState().playheadFrame + 1)}>+1</Button><Button size="sm" busy={busy === 'cut'} disabled={!!busy && busy !== 'cut'} onClick={() => { void cut(); }}>Cut faces from frame</Button></div></div>}
    <div className="fm-prune"><NumberInput label="Minimum face quality" value={threshold} min={0} max={1} step={0.01} onCommit={setThreshold} /><Button size="sm" busy={busy === 'prune'} disabled={!state.faces.length || !!busy} onClick={() => { void prune(); }}>Prune below threshold</Button></div>
    {busy && <p role="status">{busy === 'add' ? 'Reading faces…' : `${busy} in progress…`}</p>}
    {error && <p className="fm-error" role="alert">Face set operation failed: {error}</p>}
    {result && <p className="fm-success" role="status">Built {result}</p>}
    {!state.faces.length && !busy ? <Empty title="Face set builder is empty" icon={ScanFace}>Add photos of one person or a clip, review the detected faces, then build an .fsz file.</Empty> : <><Coverage<BuilderReply> count={state.faces.length} onReply={take} onPick={(i) => { const card = faceList.current?.children[i]; if (card instanceof HTMLElement) { card.scrollIntoView({ block: 'nearest' }); card.focus(); } }} /><div ref={faceList} className="fm-builder-grid">{state.faces.map((face, index) => <article tabIndex={-1} className="fm-builder-face" key={`${face.slice(0, 40)}-${index}`}><img src={face} alt={`Builder face ${index + 1}`} /><div><strong>Face {index + 1}</strong><span>{typeof state.scores[index] === 'number' ? `Quality ${(state.scores[index]! * 100).toFixed(0)}%` : 'Quality not reported'}</span><Button size="sm" variant="danger" onClick={() => { void remove(index); }}>Remove face</Button></div></article>)}</div></>}
    {faces > 0 && <p className="fm-muted">The cast currently contains {faces} saved source entr{faces === 1 ? 'y' : 'ies'}.</p>}
  </div>;
}

export default function FaceManager() {
  const sources = useStudio((s) => s.sources);
  const busy = useStudio((s) => s.busy === 'sources');
  const photoInput = useRef<HTMLInputElement>(null);
  const [tab, setTab] = useState<'people' | 'pairs' | 'builder' | 'blend'>('people');
  const addPhotos = async (files: FileList | null) => {
    if (!files?.length) return;
    if (!await confirmAuthorization('adding these source face photos to the cast', Array.from(files, (f) => f.name))) return;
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
    <header className="fm-head"><div><h1>Face Manager</h1><p>Build the cast, group people in a clip, and pair each person with a source.</p></div><div className="fm-head-actions"><input ref={photoInput} className="sr-only" type="file" multiple accept="image/*,.fsz,.fsz3d" aria-label="Add source face photos" onChange={(e) => { void addPhotos(e.target.files); e.target.value = ''; }} /><Button icon={ScanFace} busy={busy} onClick={() => photoInput.current?.click()}>Add source photos</Button><Button onClick={() => { window.location.hash = '#/studio'; }}>Open Studio</Button></div></header>
    <div className="fm-tabs"><Button pressed={tab === 'people'} onClick={() => setTab('people')}>People and angles</Button><Button pressed={tab === 'pairs'} onClick={() => setTab('pairs')}>Face pairs</Button><Button pressed={tab === 'builder'} onClick={() => setTab('builder')}>Faceset builder</Button><Button pressed={tab === 'blend'} onClick={() => setTab('blend')}>Blend identities</Button></div>
    {tab === 'people' && <Pane title="People in the clip" className="fm-pane" padded={false}><PeopleDesk /></Pane>}
    {tab === 'pairs' && <Pane title="Face pairs" className="fm-pane"><FacePairs /></Pane>}
    {tab === 'builder' && <Pane title="Faceset builder" className="fm-pane"><Builder /></Pane>}
    {tab === 'blend' && <Pane title="Blend identities" className="fm-pane"><Blend /></Pane>}
    {!sources.length && <p className="fm-next">Add one or more source photos to the Studio cast, then capture people in a clip to make face pairs.</p>}
  </div>;
}
