// The material on the bench: the faces to put in, the clips to work on, and who becomes whom.
import { useState, type FormEvent } from 'react';
import { ArrowRight, Ellipsis, FolderSearch, ImagePlus, Images, Library as LibraryIcon, Plus, UserPlus } from 'lucide-react';
import { askFirst, confirmFirst } from '@state/ask';
import { notify } from '@state/notices';
import { messageOf } from '../engine/api';
import { useStudioPrefs } from '@state/studioPrefs';
import { bridge } from '@desktop/bridge';
import { useQueue, type SourceInfo, type TargetMedia } from '../engine';
import { asCorners, duplicateSources, frameUrl, isSelectedPerson, mappedSource, RESCAN, type Person } from '../engine/models/people';
import { usePersonStats, type PersonStat } from '../engine/models/personStats';
import { baseName, clock } from '../engine/models/format';
import { currentTarget, useStudio } from '../engine/studio';
import { useLibrary } from '../engine/useLibrary';
import { go } from '../shell/router';
import { Button, Dialog, Empty, ErrorState, FrameImg, IconButton, MediaCard, Menu, SearchBox, Section, Select, Skeleton, TextInput, VirtualGrid, VirtualList } from '../ui';
import { addByPath, holdInput, pickMedia, studio } from './actions';
import { SettingSelect } from './settingControls';
import { pathsIn } from './rules';
import { usePeople } from './usePeople';

const MANY = 50;

// ── faces ───────────────────────────────────────────────────────────────────
const photos = (n: number | undefined) => (n && n > 1 ? `${n} photos` : '1 photo');

function FaceTile({ src, info, index, count, twin }: { src: string; info: SourceInfo | undefined; index: number; count: number; twin: 'image' | 'name' | undefined }) {
  const selected = useStudio((s) => s.selectedSource === index);
  const { save } = useLibrary();
  const s = studio();
  const name = baseName(info?.name) || `Face ${index + 1}`;
  return (
    <MediaCard title={name} aspect="1 / 1" src={src} selected={selected} onOpen={() => { void s.selectSource(index); }}
      meta={twin ? 'Added twice' : photos(info?.count)}
      actions={(
        <Menu label={`Actions for ${name}`} align="end" trigger={(p) => <IconButton {...p} size="sm" icon={Ellipsis} label={`Actions for ${name}`} />} items={[
          { label: 'Save to library', onSelect: () => { void save(name.replace(/\.[^.]+$/, ''), index); } },
          { label: 'Move earlier', disabled: index === 0, why: 'It is the first face', onSelect: () => { void s.moveSource(index, index - 1); } },
          { label: 'Move later', disabled: index === count - 1, why: 'It is the last face', onSelect: () => { void s.moveSource(index, index + 1); } },
          '-',
          { label: 'Remove', danger: true, onSelect: () => { void s.removeSource(index); } },
        ]} />
      )} />
  );
}

function Faces() {
  const sources = useStudio((s) => s.sources);
  const info = useStudio((s) => s.sourcesInfo);
  const busy = useStudio((s) => s.busy === 'sources');
  const [library, setLibrary] = useState(false);
  const twins = duplicateSources(sources, info);
  const twinCount = Object.keys(twins).length;
  const s = studio();
  return (
    <Section title="Faces" collapsible={false} aside={(
      <>
        <span className="count">{sources.length || ''}</span>
        <Button size="sm" icon={ImagePlus} busy={busy} onClick={() => { void pickMedia('source'); }}>Add face</Button>
        <Menu label="More ways to add faces" align="end" trigger={(p) => <IconButton {...p} size="sm" icon={Ellipsis} label="More for faces" />} items={[
          { label: 'One person from many photos', icon: Images, onSelect: () => document.getElementById('st-photo-set')?.click() },
          { label: 'From the library', icon: LibraryIcon, onSelect: () => setLibrary(true) },
          { label: 'Build a faceset', icon: UserPlus, onSelect: () => go('faces') },
          '-',
          { label: 'Redraw thumbnails from the front', disabled: !sources.length, why: 'No faces yet', onSelect: () => { void s.frontalThumbs(); } },
          { label: 'Remove repeats', disabled: !twinCount, why: 'No face was added twice', onSelect: () => { void s.removeSources(Object.keys(twins).map(Number)); } },
          { label: 'Remove all faces', danger: true, disabled: !sources.length, why: 'No faces yet', onSelect: () => { void confirmFirst({ title: `Remove all ${sources.length} faces?`, facts: ['The photos and facesets on disk stay'], verb: 'Remove' }).then((ok) => { if (ok) void s.clearSources(); }); } },
        ]} />
      </>
    )}>
      <input id="st-photo-set" type="file" multiple accept="image/*" hidden aria-label="Photos of one person" onChange={(e) => { void s.addSourceSet(e.target.files); e.target.value = ''; }} />
      {!sources.length
        ? <p className="st-note">Add a clear photo of the person whose face goes into the clip, or drop one anywhere on the left half.</p>
        : sources.length > MANY
          ? <div className="st-many"><VirtualGrid label="Faces" items={sources} getKey={(_, i) => info[i]?.id ?? i} minWidth={96} cellHeight={(w) => w + 44} render={(src, i) => <FaceTile src={src} info={info[i]} index={i} count={sources.length} twin={twins[i]} />} /></div>
          : <div className="st-tiles">{sources.map((src, i) => <FaceTile key={info[i]?.id ?? i} src={src} info={info[i]} index={i} count={sources.length} twin={twins[i]} />)}</div>}
      <LibraryDialog open={library} onClose={() => setLibrary(false)} />
    </Section>
  );
}

function LibraryDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  return <Dialog open={open} onClose={onClose} title="Add a face from the library" size="lg">{open && <LibraryPicker onDone={onClose} />}</Dialog>;
}

function LibraryPicker({ onDone }: { onDone: () => void }) {
  const { entries, error, reload, loadInto } = useLibrary();
  const [query, setQuery] = useState('');
  const [busy, setBusy] = useState('');
  if (error) return <ErrorState title="The library did not load" error={error} onRetry={() => { void reload(); }} />;
  if (!entries) return <Skeleton lines={4} label="Loading the library" />;
  if (!entries.length) return <Empty title="The library is empty" icon={LibraryIcon}>Save a face from the Studio, or build a faceset in the Face Manager.</Empty>;
  const shown = entries.filter((e) => e.name.toLowerCase().includes(query.trim().toLowerCase()));
  const load = async (e: (typeof entries)[number]) => {
    setBusy(e.filename);
    const done = await loadInto(e);
    setBusy('');
    if (done) onDone();
  };
  return (
    <div className="st-stack">
      <SearchBox label="Search the library" value={query} onChange={setQuery} />
      <div className="st-library">
        <VirtualGrid label="Facesets" items={shown} getKey={(e) => e.filename} minWidth={112} cellHeight={(w) => w + 44}
          render={(e) => <MediaCard title={e.name} aspect="1 / 1" src={e.thumb} meta={busy === e.filename ? 'Adding' : e.faces ? photos(e.faces) : ''} onOpen={() => { void load(e); }} />} />
      </div>
    </div>
  );
}

// ── clips ───────────────────────────────────────────────────────────────────
const lengthOf = (t: TargetMedia) => ((t.frames ?? 0) > 1 ? clock((t.frames ?? 0) / (t.fps || 30)) : 'Picture');

function ClipRow({ clip, index }: { clip: TargetMedia; index: number }) {
  const selected = useStudio((s) => s.selectedTarget === index);
  const size = clip.width && clip.height ? `${clip.width} x ${clip.height}` : '';
  return (
    <div className="st-item" data-selected={selected || undefined}>
      <button type="button" className="st-item-open" aria-pressed={selected} onClick={() => { void studio().selectTarget(index); }}>
        <span className="st-still"><FrameImg src={frameUrl(index, clip.start_frame || 1, 160)} alt="" /></span>
        <span className="st-words"><span>{clip.name}</span><span className="figures">{[lengthOf(clip), size].filter(Boolean).join('  ')}</span></span>
      </button>
      <Menu label={`Actions for ${clip.name}`} align="end" trigger={(p) => <IconButton {...p} size="sm" icon={Ellipsis} label={`Actions for ${clip.name}`} />} items={[
        { label: 'Remove from the Studio', danger: true, onSelect: () => { void studio().removeTarget(index); } },
      ]} />
    </div>
  );
}

function PathDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  const recent = useStudioPrefs((s) => s.recentTargets);
  const [text, setText] = useState('');
  const add = async (paths: string[]) => { if (!paths.length) return; onClose(); setText(''); await addByPath(paths); };
  const submit = (e: FormEvent) => { e.preventDefault(); void add(pathsIn(text)); };
  return (
    <Dialog open={open} onClose={onClose} title="Add clips by path" footer={<Button variant="key" disabled={!pathsIn(text).length} why="Type a path first" onClick={() => { void add(pathsIn(text)); }}>Add</Button>}>
      <form className="st-stack" onSubmit={submit}>
        <TextInput label="Path on this computer" layout="stack" figures value={text} onChange={setText} placeholder="D:\clips\scene.mp4" hint="The file is read where it is, without a copy. Separate several paths with a semicolon" />
        {recent.length > 0 && (
          <div>
            <h3>Recent</h3>
            {recent.slice(0, 8).map((p) => <Button key={p} variant="quiet" className="st-path figures" onClick={() => { void add([p]); }}>{p}</Button>)}
          </div>
        )}
      </form>
    </Dialog>
  );
}

function Clips() {
  const targets = useStudio((s) => s.targets);
  const busy = useStudio((s) => s.busy === 'targets');
  const queue = useQueue();
  const [byPath, setByPath] = useState(false);
  const s = studio();
  const batchAll = async () => {
    const { jobs, skipped } = await s.stageEveryTarget();
    if (skipped.length) notify(`${skipped.length} clips were left out: ${skipped.slice(0, 3).map((x) => `${x.name} (${x.why})`).join(', ')}`, 'warn');
    if (jobs.length && await queue.addMany(jobs)) notify(`${jobs.length} clips added to the batch`);
  };
  return (
    <Section title="Clips" collapsible={false} aside={(
      <>
        <span className="count">{targets.length || ''}</span>
        <Button size="sm" icon={Plus} busy={busy} onClick={() => { void pickMedia('target'); }}>Add target</Button>
        <Menu label="More for clips" align="end" trigger={(p) => <IconButton {...p} size="sm" icon={Ellipsis} label="More for clips" />} items={[
          { label: 'Add by path', icon: FolderSearch, onSelect: () => setByPath(true) },
          { label: 'Add every clip to the batch', disabled: targets.length < 2, why: 'Needs two clips or more', onSelect: () => { void batchAll(); } },
          '-',
          { label: 'Remove all clips', danger: true, disabled: !targets.length, why: 'No clips yet', onSelect: () => { void confirmFirst({ title: `Remove all ${targets.length} clips?`, facts: ['The files on disk stay', 'People, zones and markers set on them are forgotten'], verb: 'Remove' }).then((ok) => { if (ok) void s.removeTargets(targets.keys()); }); } },
        ]} />
      </>
    )}>
      {!targets.length
        ? <p className="st-note">Add the video or picture to work on, or drop it anywhere on the right half.</p>
        : targets.length > MANY
          ? <div className="st-many"><VirtualList label="Clips" items={targets} getKey={(t, i) => t.media_id ?? t.id ?? i} rowHeight={48} render={(t, i) => <ClipRow clip={t} index={i} />} /></div>
          : <div className="st-items">{targets.map((t, i) => <ClipRow key={t.media_id ?? t.id ?? i} clip={t} index={i} />)}</div>}
      <PathDialog open={byPath} onClose={() => setByPath(false)} />
    </Section>
  );
}

// ── people ──────────────────────────────────────────────────────────────────
const percent = (v: number) => `${Math.round(v * 100)}%`;

function PersonRow({ person, people, stat }: { person: Person; people: Person[]; stat: PersonStat | undefined }) {
  const sources = useStudio((s) => s.sources);
  const info = useStudio((s) => s.sourcesInfo);
  const selected = useStudio((s) => isSelectedPerson(s, person));
  const mapped = useStudio((s) => mappedSource(s, person.id));
  const [renaming, setRenaming] = useState(false);
  const s = studio();
  const src = mapped !== null && mapped >= 0 ? sources[mapped] : undefined;
  const facts = [person.faceIndices.length > 1 ? `${person.faceIndices.length} angles` : '1 angle', stat?.presence != null ? `on screen ${percent(stat.presence)}` : ''];
  const remove = () => { void confirmFirst({ title: `Remove ${person.name}?`, facts: ['This person is then left as they are in the clip'], verb: 'Remove' }).then((ok) => { if (ok) void s.removePerson(person); }); };
  const merge = (into: Person) => askFirst({
    title: `Merge ${person.name} into ${into.name}?`, facts: ['Do this when both are the same person', `The angles of ${person.name} go to ${into.name}`], verb: 'Merge',
    digest: () => String(studio().selectionVersion), run: async () => { await studio().mergePerson(person, into); },
  });
  return (
    <div className="st-person" data-selected={selected || undefined}>
      <button type="button" className="st-pair" aria-pressed={selected} aria-label={`Select ${person.name}`} onClick={() => s.selectPerson(person.id, person.faceIndex)}>
        <span className="st-face"><FrameImg src={person.thumb} alt="" /></span>
        <ArrowRight aria-hidden="true" />
        <span className="st-face">{src ? <FrameImg src={src} alt="" /> : <span className="st-nobody" />}</span>
      </button>
      <div className="st-words">
        {renaming
          ? <TextInput label="Name" hideLabel ref={(el) => { el?.focus(); }} value={person.named ? person.name : ''} placeholder={person.name} onCommit={(v) => { void s.renamePerson(person, v); setRenaming(false); }} onBlur={() => setRenaming(false)} />
          : <span>{person.name}</span>}
        <span>{facts.filter(Boolean).join(', ')}</span>
      </div>
      <Menu label={`Actions for ${person.name}`} align="end" trigger={(p) => <IconButton {...p} size="sm" icon={Ellipsis} label={`Actions for ${person.name}`} />} items={[
        { label: 'Rename', onSelect: () => setRenaming(true) },
        { label: 'Add the angle on this frame', onSelect: () => { void s.addAngle(person); } },
        { label: 'Find more angles in the clip', onSelect: () => { void s.findAngles(person); } },
        ...(people.length > 1 ? ['-' as const, ...people.filter((p) => p.id !== person.id).slice(0, 8).map((p) => ({ label: `Merge into ${p.name}`, onSelect: () => merge(p) }))] : []),
        '-',
        { label: 'Remove', danger: true, onSelect: remove },
      ]} />
      <Select label={`${person.name} becomes`} hideLabel className="st-becomes" value={mapped === null ? '' : String(mapped)} onChange={(v) => s.mapPerson(person.id, v === '' ? undefined : Number(v))}
        options={[{ value: '', label: 'Becomes: by order' }, ...sources.map((_, i) => ({ value: String(i), label: `Becomes ${baseName(info[i]?.name) || `face ${i + 1}`}` })), { value: '-1', label: 'Left as is' }]} />
      {stat && stat.weak > 0 && <p className="st-note st-becomes">{`The match is weak on ${stat.weak} of ${stat.samples} checked frames. Add an angle to help`}</p>}
    </div>
  );
}

/** The biggest face on the frame: the one a person means when they say "this face". */
function mainFace(boxes: number[][]): number {
  const areas = boxes.map((b) => { const [x0, y0, x1, y1] = asCorners(b); return (x1 - x0) * (y1 - y0); });
  return Math.max(0, areas.indexOf(Math.max(...areas)));
}

function People() {
  const target = useStudio(currentTarget);
  const people = usePeople();
  const faces = useStudio((s) => s.preview.faces);
  const modes = useStudio((s) => s.meta?.face_detection_modes);
  const stats = usePersonStats(people);
  const [busy, setBusy] = useState('');
  const s = studio();
  const video = (target?.frames ?? 0) > 1;
  const run = (name: string, work: () => Promise<unknown>) => { setBusy(name); void work().catch((e: unknown) => notify(messageOf(e), 'error')).finally(() => setBusy('')); };
  /** Finding everyone again replaces the people already set up. */
  const rescan = async () => { if (!people.length || await confirmFirst(RESCAN)) await run('people', s.autoCapture); };
  const noClip = target ? null : 'Add a clip first';
  return (
    <Section title="People in the clip" collapsible={false} aside={(
      <>
        <Button size="sm" icon={UserPlus} busy={!!busy} disabled={!target} why={noClip} tip="Takes the main face on this frame. Press a face in the picture to choose another"
          onClick={() => { void run('face', () => s.captureFace({ faceIndex: mainFace(faces) })); }}>Use face</Button>
        <Menu label="More for people" align="end" trigger={(p) => <IconButton {...p} size="sm" icon={Ellipsis} label="More for people" />} items={[
          { label: `Use all ${faces.length} faces on this frame`, disabled: faces.length < 2, why: 'This frame has fewer than two faces', onSelect: () => { void run('face', () => s.captureFace({ all: true })); } },
          { label: 'Find everyone in the clip', disabled: !target, why: noClip, onSelect: () => { void rescan(); } },
          { label: 'Scan the clip and group faces', disabled: !video, why: 'Needs a video', onSelect: () => { void run('bank', s.faceBank); } },
          { label: 'Group faces that look alike', disabled: people.length < 2, why: 'Needs two people or more', onSelect: () => { void run('group', s.autoGroup); } },
          '-',
          { label: 'Remove everyone', danger: true, disabled: !people.length, why: 'No people yet', onSelect: () => { void confirmFirst({ title: 'Remove everyone?', facts: ['Who becomes whom is forgotten for this clip'], verb: 'Remove' }).then((ok) => { if (ok) void s.clearPeople(); }); } },
        ]} />
      </>
    )}>
      {busy === 'people' || busy === 'bank' ? <Skeleton lines={2} label="Looking for people in the clip" /> : null}
      {!people.length && !busy && <p className="st-note">{target ? 'Press the face to replace in the picture, or Use face.' : 'Who becomes whom shows here once there is a clip.'}</p>}
      <div className="st-items">
        {people.map((p) => <PersonRow key={p.id} person={p} people={people} stat={stats[String(p.id)]} />)}
      </div>
      {target && <SettingSelect setting="face_detection_mode" label="Who to swap" options={modes} />}
    </Section>
  );
}

/** The file inputs. Always on the page, so the guide and the palette can open them while the bin is a closed sheet. */
export function Intake() {
  return (
    <>
      <input ref={holdInput('source')} type="file" multiple accept="image/*,.fsz,.fsz3d" className="sr-only" tabIndex={-1} aria-label="Add source images"
        onChange={(e) => { void studio().addSources(e.target.files); e.target.value = ''; }} />
      <input ref={holdInput('target')} type="file" multiple accept="image/*,video/*,.mkv,.avi,.mts,.m2ts,.mxf" hidden aria-label="Clips"
        onChange={(e) => { void studio().addTargets(e.target.files); e.target.value = ''; }} />
    </>
  );
}

export function Bin() {
  return (
    <div className="st-scroll">
      <Faces />
      <Clips />
      <People />
      {bridge.isDesktop && <p className="st-note st-foot">Files are read where they are. Nothing leaves this computer.</p>}
    </div>
  );
}
